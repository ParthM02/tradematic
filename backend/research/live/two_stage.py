"""Two-stage model for Kalshi crypto contracts.

Stage 1 (outcome model): P(YES) from the underlying only, never from contract prices.
  Baseline: driftless Gaussian on log(S/K) with a blended realized-vol forecast,
  p0 = Phi(log(S/K) / (sigma * sqrt(minutes left - 0.5))). LightGBM learns corrections on
  top of logit(p0) from vol regime, seasonality, momentum, cross-asset moves and clock.
  Mirror-augmented (YES<->NO), so it cannot learn a period's overall drift.
  Trained on 15-minute contracts, 2025-12-10 .. 2026-05-31, every minute with >= 2 min left.

Stage 2 (entry model): combines stage 1 with the contract's own quote. A regularized
  logistic regression of the outcome on logit(p1), logit(mid), their gap, spread, time
  left and contract type gives the final probability p2. Entry when p2 - ask - $0.02 >
  margin (YES or NO side), first trigger per contract, held to settlement.
  Trained 2026-06-01 .. 07-15 (15-minute + hourly); margin chosen on 07-16 .. 08-13.

Tests, never used for any fit or choice:
  * 2026-08-15 .. 09-12 SOL 15-minute contracts (minute quotes, fill at the quote's ask)
  * the two recorded nights, 2026-11-17 (laptop) and 2026-11-18 (Pi), every second, all
    assets, both contract types, fill at the latest received ask.
Stage 1 features use only completed 1-minute Coinbase bars plus the current spot price.
"""
import json
import time
import urllib.request
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

import micro_model as mm

ROOT = Path(__file__).resolve().parents[2]
DATA, FRESH = ROOT / "data", ROOT / "data/fresh_20260815_20260912"
OUT = ROOT / "research/artifacts/live/two_stage"
ASSETS = ("BTC", "ETH", "SOL")
FEE = 0.02
S1_END, S2_END, VAL_END = "2026-06-01", "2026-07-16", "2026-08-14"


# ---------------------------------------------------------------- spot bars ----
def hist_bars():
    out = {}
    for a in ASSETS:
        b = pd.read_csv(FRESH / f"coinbase/{a.lower()}usd_m1_bars_coinbase.csv", usecols=["dt", "close"])
        b["m"] = pd.to_datetime(b.dt).astype("int64") // 10**9 + 60  # bar close time
        out[a] = b.set_index("m").close
    return out


def coinbase_candles(product, start, end):
    """Public Coinbase Exchange 1-minute candles (bucket start, ..., close); <= 300 per call."""
    rows, t = [], start
    while t < end:
        e = min(t + 300 * 60, end)
        url = (f"https://api.exchange.coinbase.com/products/{product}/candles?granularity=60"
               f"&start={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t))}"
               f"&end={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(e))}")
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "tradematic-research"})
                rows += json.load(urllib.request.urlopen(req, timeout=20))
                break
            except Exception:  # noqa: BLE001
                time.sleep(2**attempt)
        t = e
        time.sleep(0.15)
    df = pd.DataFrame(rows, columns=["start", "low", "high", "open", "close", "volume"]).drop_duplicates("start")
    return df.assign(m=df.start + 60).set_index("m").close.sort_index()


def live_bars():
    cache = OUT / "live_bars.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
        return {a: df[a].dropna() for a in ASSETS}
    start = int(pd.Timestamp("2026-11-08", tz="UTC").timestamp())
    end = int(pd.Timestamp("2026-11-18T08:00", tz="UTC").timestamp())
    bars = {a: coinbase_candles(f"{a}-USD", start, end) for a in ASSETS}
    pd.DataFrame(bars).to_parquet(cache)
    return bars


def minute_table(bars):
    """Per asset, features of completed bars indexed by bar close time (seconds)."""
    tab = {}
    for a, c in bars.items():
        idx = np.arange(c.index.min(), c.index.max() + 60, 60)
        c = c.reindex(idx).ffill(limit=3)
        lr = np.log(c).diff()
        f = pd.DataFrame({"C": c})
        for w in (15, 60, 240):
            f[f"rv{w}"] = np.sqrt((lr**2).rolling(w, min_periods=int(w * 0.7)).mean())
        f["seas"] = np.sqrt(pd.concat([(lr**2).rolling(60, min_periods=40).mean().shift(1440 * k)
                                       for k in range(1, 8)], axis=1).mean(axis=1))
        for L in (1, 5, 15, 60):
            f[f"r{L}"] = np.log(c / c.shift(L))
        tab[a] = f
    return tab


def stage1_features(tab, asset, t, S, K, close_s, is15):
    """Features at decision times t (s) from completed bars + current spot S."""
    m = (t // 60) * 60
    f = tab[asset].reindex(m)
    rv60 = f.rv60.values
    sig = np.sqrt(0.5 * rv60**2 + 0.5 * f.rv240.values**2)
    tau = (close_s - t) / 60.0
    x = np.log(S / K)
    X = pd.DataFrame({
        "z0": x / (sig * np.sqrt(np.maximum(tau - 0.5, 0.25))),
        "x_sig": x / sig, "tau": tau, "logsig": np.log(sig),
        "v15_60": np.log(f.rv15.values / rv60), "v60_240": np.log(rv60 / f.rv240.values),
        "seas": np.log(f.seas.values / rv60),
        "is15": is15, "aid": ASSETS.index(asset),
        "hsin": np.sin(2 * np.pi * (t % 86400) / 86400), "hcos": np.cos(2 * np.pi * (t % 86400) / 86400),
        "wkend": ((t // 86400 + 3) % 7 >= 5).astype(int),
    })
    for L in (1, 5, 15, 60):
        X[f"m{L}"] = f[f"r{L}"].values / (rv60 * np.sqrt(L))
    for j, other in enumerate(b for b in ASSETS if b != asset):
        g = tab[other].reindex(m)
        X[f"x{j}_5"] = g.r5.values / (g.rv60.values * np.sqrt(5))
        X[f"x{j}_60"] = g.r60.values / (g.rv60.values * np.sqrt(60))
    return X


S1_FEATS = ["z0", "x_sig", "tau", "logsig", "v15_60", "v60_240", "seas", "is15", "aid", "hsin", "hcos",
            "wkend", "m1", "m5", "m15", "m60", "x0_5", "x0_60", "x1_5", "x1_60"]
S1_SIGNED = ["z0", "x_sig", "m1", "m5", "m15", "m60", "x0_5", "x0_60", "x1_5", "x1_60"]


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


# ---------------------------------------------------------------- historical rows ----
def load_markets(kind, asset):
    if kind == "15m":
        frames = [pd.read_csv(DATA / f"kalshi/markets_{asset}USD.csv")]
        if (FRESH / f"kalshi/markets_{asset}USD.csv").exists():
            frames.append(pd.read_csv(FRESH / f"kalshi/markets_{asset}USD.csv"))
        m = pd.concat(frames).drop_duplicates("ticker").reset_index(drop=True)
    else:
        m = pd.read_csv(DATA / f"kalshi/markets_hourly_{asset}USD.csv",
                        usecols=["ticker", "event_ticker", "open_time", "close_time", "floor_strike",
                                 "strike_type", "result"])
        m = m[m.strike_type == "greater"]
    m = m[m.result.isin(["yes", "no"])].copy()
    m["open_s"] = pd.to_datetime(m.open_time, format="ISO8601", utc=True).astype("int64") // 10**9
    m["close_s"] = pd.to_datetime(m.close_time, format="ISO8601", utc=True).astype("int64") // 10**9
    if kind != "15m":
        m = m[m.close_s - m.open_s == 3600]
    m["y"] = (m.result == "yes").astype(int)
    return m[["ticker", "event_ticker", "open_s", "close_s", "floor_strike", "y"]]


def load_quotes(kind, asset):
    paths = [DATA / f"kalshi/candles_{asset}USD.csv"] if kind == "15m" else [DATA / f"kalshi/candles_hourly_{asset}USD.csv"]
    if kind == "15m" and (FRESH / f"kalshi/candles_{asset}USD.csv").exists():
        paths.append(FRESH / f"kalshi/candles_{asset}USD.csv")
    q = pd.concat([pd.read_csv(p, usecols=["ticker", "end_ts", "yes_bid", "yes_ask"]) for p in paths])
    q = q.dropna().drop_duplicates(["ticker", "end_ts"])
    return q[(q.yes_ask < 1) & (q.yes_bid > 0)]


def historical_rows(tab):
    """Stage-1 rows (15m, every minute, quotes optional) and quoted rows for both types."""
    rows = []
    for a in ASSETS:
        for kind in ("15m", "hourly"):
            m = load_markets(kind, a)
            q = load_quotes(kind, a)
            if kind == "15m":
                k = np.arange(1, 14)
                g = m.loc[m.index.repeat(len(k))].copy()
                g["t"] = g.open_s + 60 * np.tile(k, len(m))
                g = g.merge(q.rename(columns={"end_ts": "t"}), on=["ticker", "t"], how="left")
            else:
                g = q.rename(columns={"end_ts": "t"}).merge(m, on="ticker")
                g = g[(g.yes_ask - g.yes_bid <= 0.05)]
                g = g[((g.yes_ask + g.yes_bid) / 2).between(0.03, 0.97)]
            g = g[(g.close_s - g.t >= 120) & (g.t > g.open_s)]
            S = tab[a].C.reindex(g.t.values).values  # last completed bar close = spot at t
            ok = np.isfinite(S)
            g, S = g[ok], S[ok]
            X = stage1_features(tab, a, g.t.values, S, g.floor_strike.values, g.close_s.values,
                                int(kind == "15m"))
            X.index = g.index
            g = pd.concat([g, X], axis=1)
            g["asset"], g["kind"] = a, kind
            rows.append(g)
            print(f"  {a} {kind}: {len(g):,} rows, {g.ticker.nunique():,} contracts, "
                  f"{pd.to_datetime(g.t.min(), unit='s'):%Y-%m-%d} .. {pd.to_datetime(g.t.max(), unit='s'):%Y-%m-%d}",
                  flush=True)
    H = pd.concat(rows, ignore_index=True)
    H["day"] = pd.to_datetime(H.t, unit="s")
    return H.dropna(subset=S1_FEATS)


# ---------------------------------------------------------------- stage 1 ----
def p0(X):
    return norm.cdf(X.z0.values)


def fit_stage1(tr):
    m = tr.copy()
    for c in S1_SIGNED:
        m[c] = -m[c]
    m["y"] = 1 - m["y"]
    t = pd.concat([tr, m], ignore_index=True)
    w = 1.0 / t.groupby("ticker").t.transform("size")
    clf = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=2000,
                             subsample=0.7, subsample_freq=1, colsample_bytree=0.8, reg_lambda=20, verbose=-1)
    clf.fit(t[S1_FEATS], t.y, sample_weight=w, init_score=logit(p0(t)))
    return clf


def stage1_predict(clf, X):
    return 1 / (1 + np.exp(-(clf.predict(X[S1_FEATS], raw_score=True) + logit(p0(X)))))


def scores(d, p, label):
    w = 1.0 / d.groupby("ticker").t.transform("size")
    y = d.y.values

    def b(q):
        return float(np.sum(w * (q - y) ** 2) / w.sum())

    def ll(q):
        q = np.clip(q, 1e-4, 1 - 1e-4)
        return float(-np.sum(w * (y * np.log(q) + (1 - y) * np.log(1 - q))) / w.sum())

    def acc(q):
        return float(np.sum(w * ((q > 0.5) == y)) / w.sum())

    return {"set": label, "contracts": d.ticker.nunique(), "brier": b(p), "logloss": ll(p), "acc": acc(p)}


# ---------------------------------------------------------------- stage 2 ----
def s2_X(d, p1):
    l1, lm = logit(p1), logit(d.mid.values)
    tau = np.log(d.tau.values)
    return np.c_[l1, lm, l1 - lm, np.abs(l1 - lm), d.spr.values, tau, d.is15.values,
                 l1 * tau, lm * tau, (l1 - lm) * d.is15.values]


def fit_stage2(d, p1):
    X, y = s2_X(d, p1), d.y.values
    Xm = s2_X(d.assign(mid=1 - d.mid), 1 - p1)  # mirror
    w = 1.0 / d.groupby("ticker").t.transform("size").values
    lr = LogisticRegression(C=1.0, max_iter=2000)
    lr.fit(np.r_[X, Xm], np.r_[y, 1 - y], sample_weight=np.r_[w, w])
    return lr


def entries(d, p2, margin, gap=None):
    """First entry per contract (or one per `gap` s) when p2 beats the ask + fee by `margin`."""
    eY, eN = p2 - d.ya.values - FEE, (1 - p2) - d.na.values - FEE
    edge = np.maximum(eY, eN)
    x = d.assign(edge=edge, yes=eY >= eN)[edge > margin].sort_values(["ticker", "t"])
    if gap is None:
        x = x.groupby("ticker").head(1)
    else:
        keep, last = [], {}
        for i, tk, t in zip(x.index, x.ticker, x.t):
            if t - last.get(tk, -10**12) >= gap:
                keep.append(i)
                last[tk] = t
        x = x.loc[keep]
    x["px"] = np.where(x.yes, x.ya, x.na)
    x["win"] = np.where(x.yes, x.y, 1 - x.y)
    x["pnl"] = x.win - x.px - FEE
    return x


def ci(x, col="pnl", key="event_ticker"):
    if len(x) < 2:
        return np.nan, np.nan
    ev = x.groupby(key)[col].agg(["sum", "size"])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(ev), (2000, len(ev)))
    m = ev["sum"].values[idx].sum(1) / ev["size"].values[idx].sum(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def summarize(x, label):
    lo, hi = ci(x)
    return {"set": label, "trades": len(x), "events": x.event_ticker.nunique() if len(x) else 0,
            "win": x.win.mean() if len(x) else np.nan, "px": x.px.mean() if len(x) else np.nan,
            "pred_edge": x.edge.mean() if len(x) else np.nan, "pnl": x.pnl.mean() if len(x) else np.nan,
            "ci_lo": lo, "ci_hi": hi, "total": x.pnl.sum() if len(x) else 0.0}


# ---------------------------------------------------------------- live rows ----
def live_rows(src, tab):
    P = pd.read_parquet(mm.OUT / f"micro_panel_{src}.parquet")
    st = pd.read_parquet(mm.SOURCES[src] / "settlements.parquet").drop_duplicates("ticker")
    st["close_s"] = pd.to_datetime(st.close_time).astype("int64") // 10**9
    P = P.merge(st[["ticker", "floor_strike", "close_s"]], on="ticker")
    spot = mm.spot_series(mm.SOURCES[src])
    out = []
    for a, g in P.groupby(P.aid.map(dict(enumerate(ASSETS)))):
        S = np.exp(spot[a][0].reindex(g.t.values).values)
        X = stage1_features(tab, a, g.t.values, S, g.floor_strike.values, g.close_s.values, g.is15.values)
        X.index = g.index
        out.append(pd.concat([g.drop(columns=["is15", "aid"]), X], axis=1))
    L = pd.concat(out).rename(columns={"y_set": "y", "event": "event_ticker"})
    L["src"] = src
    return L.dropna(subset=S1_FEATS)


def main():
    pd.set_option("display.width", 230)
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "historical_rows.parquet"
    tab = minute_table(hist_bars())
    if cache.exists():
        H = pd.read_parquet(cache)
    else:
        print("building historical rows")
        H = historical_rows(tab)
        H.to_parquet(cache)
    H["mid"] = (H.yes_bid + H.yes_ask) / 2
    H["spr"] = H.yes_ask - H.yes_bid
    H["ya"], H["na"] = H.yes_ask, 1 - H.yes_bid
    s1_tr = H[(H.day < S1_END) & (H.kind == "15m")]
    print(f"stage 1 training: {len(s1_tr):,} rows, {s1_tr.ticker.nunique():,} contracts")
    clf = fit_stage1(s1_tr)
    H["p0"] = p0(H)
    H["p1"] = stage1_predict(clf, H)
    imp = pd.Series(clf.booster_.feature_importance("gain"), S1_FEATS).sort_values(ascending=False)
    print("stage 1 top features:", ", ".join(f"{k} {v/imp.sum():.0%}" for k, v in imp.head(8).items()))

    q = H[H.yes_bid.notna() & (H.spr <= 0.05) & H.mid.between(0.03, 0.97)]
    s2_tr = q[(q.day >= S1_END) & (q.day < S2_END)]
    s2_va = q[(q.day >= S2_END) & (q.day < VAL_END)]
    test_sol = q[(q.day >= "2026-08-15") & (q.asset == "SOL") & (q.kind == "15m")]

    live_tab = minute_table(live_bars())
    lv = pd.concat([live_rows("laptop", live_tab), live_rows("pi", live_tab)], ignore_index=True)
    lv["tau"] = lv["tau"]  # minutes left, as in stage 1
    lv["p0"], lv["p1"] = p0(lv), stage1_predict(clf, lv)

    print("\n=== stage 1 (no contract prices) vs the market's own mid, contract-weighted ===")
    rows = []
    for label, d in [("stage-2 train Jun-Jul15", s2_tr), ("validation Jul16-Aug13", s2_va),
                     ("TEST SOL 15m Aug15-Sep12", test_sol), ("TEST live nights", lv)]:
        for nm, sub in [("all", slice(None)), ("15m", d.is15 == 1), ("hourly", d.is15 == 0)]:
            dd = d[sub] if nm != "all" else d
            if dd.ticker.nunique() < 20:
                continue
            for model, p in [("baseline p0", dd.p0.values), ("stage 1", dd.p1.values), ("market mid", dd.mid.values)]:
                rows.append({**scores(dd, p, label), "subset": nm, "model": model})
    r = pd.DataFrame(rows)
    print(r.pivot_table(index=["set", "subset"], columns="model", values=["brier", "acc"], sort=False).round(4).to_string())

    lr = fit_stage2(s2_tr, s2_tr.p1.values)
    coef = dict(zip(["logit_p1", "logit_mid", "gap", "|gap|", "spread", "log_tau", "is15", "p1*tau", "mid*tau",
                     "gap*is15"], lr.coef_[0].round(3)))
    print("\nstage 2 coefficients:", coef)
    for d in (s2_va, test_sol, lv):
        d["p2"] = lr.predict_proba(s2_X(d, d.p1.values))[:, 1]

    print("\n=== stage 2 (entry model) probability quality ===")
    rows = []
    for label, d in [("validation", s2_va), ("TEST SOL", test_sol), ("TEST live", lv)]:
        for model, p in [("stage 2", d.p2.values), ("market mid", d.mid.values)]:
            rows.append({**scores(d, p, label), "model": model})
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    print("\n=== entries: p2 - ask - $0.02 > margin, first trigger per contract, hold to settlement ===")
    rows = []
    for margin in (0.0, 0.01, 0.02, 0.03, 0.05, 0.08):
        rows.append({**summarize(entries(s2_va, s2_va.p2.values, margin), "validation"), "margin": margin})
    v = pd.DataFrame(rows)
    print(v.round(4).to_string(index=False))
    ok = v[v.trades >= 50]
    best = float(ok.sort_values("pnl").iloc[-1].margin) if len(ok) else 0.02
    print(f"\nvalidation-chosen margin: {best}")
    rows = [summarize(entries(test_sol, test_sol.p2.values, best), "TEST SOL 15m (first entry/contract)")]
    for src in ("laptop", "pi"):
        d = lv[lv.src == src]
        rows.append(summarize(entries(d, d.p2.values, best), f"TEST live {src} (first entry/contract)"))
        rows.append(summarize(entries(d, d.p2.values, best, gap=60), f"TEST live {src} (one per 60 s)"))
    for nm, sub in [("15m", lv.is15 == 1), ("hourly", lv.is15 == 0)]:
        d = lv[sub]
        rows.append(summarize(entries(d, d.p2.values, best), f"TEST live both nights, {nm}"))
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    lv.to_parquet(OUT / "live_scored.parquet")


if __name__ == "__main__":
    main()
