"""Sub-minute two-stage model on recorded ticks, with sliding-window features.

Grid: one row per contract per second (decision at the end of second s, using only
messages received by then). Windows W in (1, 2, 5, 10, 30, 60, 120, 300) s.

Stage 1, outcome model (no contract prices):
  LightGBM predicts the Coinbase mid's log return over the next h in (10, 30, 60, 120) s
  from spot microstructure on sliding windows: taker buy/sell imbalance and intensity,
  top-of-book size imbalance, spread, returns / range / jumps in vol units, second-level
  realized vol, and the other two assets' moves. One training row per asset per second,
  mirror-augmented (all directional inputs and the target negated) so it cannot learn a
  night's drift. The drift is turned into P(YES) with the exact settlement-average math:
  settlement = mean of the index over the final 60 s, so inside that window the known
  seconds are fixed and only the rest is random. Coinbase -> index basis per asset is
  estimated from training-night settlements only.

Stage 2, entry model (uses contract prices):
  LightGBM classifier of the settlement outcome, boosted on top of the market's own
  log-odds (init_score), so it only learns corrections to the price. Inputs: the Webull
  ladder (imbalance at 1/3/10 levels, depth shape, queue depletion, update rate), Kalshi
  taker flow / trade size / sweeps / time since last trade, mid dynamics, Kalshi-vs-spot
  lag residuals per window, the stage-1 gap logit(p1) - logit(mid), and for hourly
  contracts the strike's residual from the whole ladder's fitted probit curve and the
  ladder's implied vol vs realized vol. Contract-weighted, mirror-augmented.
  Entry: p2 - ask - $0.02 > margin at the visible ask, first trigger per contract, held to
  settlement.

Split: laptop night (2026-11-17): first 80% of time = train, last 20% = validation (margin
choice); then both models are refit on the whole laptop night. Pi night (2026-11-18) is the
test set, touched once at the end.
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import micro_model as mm  # noqa: E402

OUT = mm.OUT / "tick_model"
ASSETS = ("BTC", "ETH", "SOL")
WIN = (1, 2, 5, 10, 30, 60, 120, 300)
HZ = (10, 30, 60, 120)
FEE = 0.02


# ================================================================ helpers ====
def wsum(x, w):
    """Trailing sum over the last w seconds (inclusive) on a regular 1 s grid."""
    c = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x, nan=0.0))])
    i = np.arange(1, len(x) + 1)
    return c[i] - c[np.maximum(i - w, 0)]


def roll_max(s, w):
    return s.rolling(w, min_periods=1).max().values


def roll_min(s, w):
    return s.rolling(w, min_periods=1).min().values


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


# ================================================================ spot (stage 1 inputs) ====
def spot_frame(src):
    """Per asset, a 1 s Coinbase feature frame indexed by second (recv time)."""
    d = mm.SOURCES[src]
    tk = pd.read_parquet(d / "cb_ticker.parquet", columns=["product", "recv", "bid", "ask", "bid_sz", "ask_sz"])
    mt = pd.read_parquet(d / "cb_match.parquet", columns=["product", "recv", "size", "side", "price"])
    out = {}
    for prod, g in tk.groupby("product"):
        a = prod.split("-")[0]
        s = g.recv // 1000
        last = g.groupby(s).last()
        idx = np.arange(last.index.min(), last.index.max() + 1)
        last = last.reindex(idx).ffill()
        f = pd.DataFrame(index=idx)
        f["lmid"] = np.log((last.bid + last.ask) / 2)
        f["spr_bp"] = (last.ask - last.bid) / ((last.bid + last.ask) / 2) * 1e4
        f["top_imb"] = ((last.bid_sz - last.ask_sz) / (last.bid_sz + last.ask_sz)).values
        r1 = f.lmid.diff().fillna(0).values
        f["vol300"] = np.sqrt(wsum(r1**2, 300) / 300)
        f["vol60"] = np.sqrt(wsum(r1**2, 60) / 60)
        m = mt[mt["product"] == prod]
        ms = m.recv // 1000
        buy = m["size"].where(m.side == "sell", 0.0).groupby(ms).sum().reindex(idx, fill_value=0.0).values  # taker buys
        sell = m["size"].where(m.side == "buy", 0.0).groupby(ms).sum().reindex(idx, fill_value=0.0).values
        n = m.groupby(ms).size().reindex(idx, fill_value=0).values.astype(float)
        vol_scale = np.maximum(f.vol300.values, 1e-6)
        base_n = wsum(n, 300) / 300 + 1e-3
        base_v = wsum(buy + sell, 300) / 300 + 1e-9
        for w in WIN:
            f[f"ret{w}"] = (f.lmid - f.lmid.shift(w)).values / (vol_scale * np.sqrt(w))
            if w >= 2:
                b, s_ = wsum(buy, w), wsum(sell, w)
                f[f"ofi{w}"] = (b - s_) / (b + s_ + 1e-12)
                f[f"intens{w}"] = np.log((wsum(n, w) / w) / base_n + 1e-3)
                f[f"vrel{w}"] = np.log((wsum(buy + sell, w) / w) / base_v + 1e-3)
            if w >= 10:
                f[f"rng{w}"] = (roll_max(f.lmid, w) - roll_min(f.lmid, w)) / (vol_scale * np.sqrt(w))
                f[f"pos{w}"] = ((f.lmid.values - roll_min(f.lmid, w)) /
                                (roll_max(f.lmid, w) - roll_min(f.lmid, w) + 1e-12)) - 0.5
        f["jump10"] = pd.Series(np.abs(r1)).rolling(10, min_periods=1).max().values / vol_scale
        f["imb5"] = pd.Series(f.top_imb.values).rolling(5, min_periods=1).mean().values
        f["vratio"] = np.log(f.vol60 / vol_scale + 1e-6)
        for h in HZ:
            f[f"fut{h}"] = (f.lmid.shift(-h) - f.lmid).values  # target only
        out[a] = f
    for a in ASSETS:  # cross-asset inputs
        others = [b for b in ASSETS if b != a]
        for j, b in enumerate(others):
            g = out[b].reindex(out[a].index)
            for w in (1, 5, 30):
                out[a][f"x{j}_ret{w}"] = g[f"ret{w}"].values
            out[a][f"x{j}_ofi10"] = g["ofi10"].values
    return out


S1_SIGNED = ([f"ret{w}" for w in WIN] + [f"ofi{w}" for w in WIN if w >= 2] + [f"pos{w}" for w in WIN if w >= 10]
             + ["top_imb", "imb5"] + [f"x{j}_ret{w}" for j in (0, 1) for w in (1, 5, 30)] + ["x0_ofi10", "x1_ofi10"])
S1_FEATS = (S1_SIGNED + [f"intens{w}" for w in WIN if w >= 2] + [f"vrel{w}" for w in WIN if w >= 2]
            + [f"rng{w}" for w in WIN if w >= 10] + ["jump10", "vratio", "spr_bp", "aid"])
# No clock features: with one training night, time of day identifies the night's own price
# path, and the model memorizes it (seen as top importance + negative validation correlation).


def s1_rows(spot, t_lo=None, t_hi=None):
    rows = []
    for a, f in spot.items():
        g = f.copy()
        g["aid"] = ASSETS.index(a)
        g["hsin"], g["hcos"] = np.sin(2 * np.pi * (g.index % 86400) / 86400), np.cos(2 * np.pi * (g.index % 86400) / 86400)
        g["asset"], g["t"] = a, g.index
        if t_lo is not None:
            g = g[(g.t >= t_lo) & (g.t < t_hi)]
        rows.append(g.iloc[300:])  # need a full 300 s lookback
    return pd.concat(rows, ignore_index=True)


def fit_stage1(rows):
    models = {}
    for h in HZ:
        d = rows.dropna(subset=[f"fut{h}"])
        y = d[f"fut{h}"] / (d.vol300.clip(lower=1e-6) * np.sqrt(h))  # target in vol units
        m = d.copy()
        for c in S1_SIGNED:
            m[c] = -m[c]
        X = pd.concat([d[S1_FEATS], m[S1_FEATS]], ignore_index=True)
        Y = np.r_[y.values, -y.values]
        models[h] = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=1000,
                                      subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=20,
                                      verbose=-1).fit(X, np.clip(Y, -6, 6))
    return models


def stage1_drift(models, rows):
    """Predicted log drift for each horizon (log units)."""
    return {h: models[h].predict(rows[S1_FEATS]) * rows.vol300.clip(lower=1e-6).values * np.sqrt(h) for h in HZ}


# ================================================================ Kalshi panel ====
def kalshi_panel(src, spot):
    d = mm.SOURCES[src]
    st = pd.read_parquet(d / "settlements.parquet")
    st = st[st.type == "settlement"].drop_duplicates("ticker").copy()
    st["close_s"] = pd.to_datetime(st.close_time).astype("int64") // 10**9
    st["y"] = (st.result == "yes").astype(int)
    st["asset"] = st.ticker.str.extract(r"KX(BTC|ETH|SOL)")[0]
    st["is15"] = st.ticker.str.contains("15M").astype(int)
    q = pd.read_parquet(d / "wb_quote.parquet", columns=["symbol", "recv", "yes_bid", "no_bid", "yes_sz", "no_sz"])
    q = q[q.symbol.isin(st.ticker) & q.yes_bid.notna() & q.no_bid.notna()]
    tk = pd.read_parquet(d / "wb_tick.parquet", columns=["symbol", "recv", "yes_price", "volume", "side", "trade_id"])
    tk = tk[tk.symbol.isin(st.ticker)].drop_duplicates("trade_id")
    qg, tg = dict(tuple(q.groupby("symbol"))), dict(tuple(tk.groupby("symbol")))
    out = []
    for m in st.itertuples():
        if m.ticker not in qg or m.asset not in spot:
            continue
        g = qg[m.ticker]
        sec = g.recv // 1000
        upd = sec.value_counts().sort_index()
        last = g.groupby(sec).last()
        idx = np.arange(last.index.min(), m.close_s)
        if len(idx) < 400:
            continue
        L = last.reindex(idx).ffill()
        df = pd.DataFrame(index=idx)
        yb, nb = L.yes_bid.values, L.no_bid.values
        df["ya"], df["na"] = 1 - nb, 1 - yb
        df["mid"] = (df.ya + yb) / 2
        df["spr"] = df.ya - yb
        ys = L.yes_sz.map(lambda v: np.asarray(v, float) if v is not None else np.array([np.nan]))
        ns = L.no_sz.map(lambda v: np.asarray(v, float) if v is not None else np.array([np.nan]))
        for k in (1, 3, 10):
            a_ = ys.map(lambda v, k=k: np.nansum(v[:k])).values
            b_ = ns.map(lambda v, k=k: np.nansum(v[:k])).values
            df[f"bimb{k}"] = (a_ - b_) / (a_ + b_ + 1e-9)
            if k == 1:
                top_y, top_n = a_, b_
            if k == 10:
                tot = a_ + b_
        df["top_share"] = (top_y + top_n) / (tot + 1e-9)
        df["log_depth"] = np.log1p(tot)
        micro = (yb * top_n + df.ya.values * top_y) / (top_y + top_n + 1e-9)
        df["micro_off"] = (micro - df.mid.values) / np.maximum(df.spr.values, 0.01)
        n_upd = upd.reindex(idx, fill_value=0).values.astype(float)
        mid = pd.Series(df.mid.values, idx)
        for w in (5, 30):
            df[f"upd{w}"] = np.log1p(wsum(n_upd, w))
            df[f"dimb{w}"] = df.bimb1.values - df.bimb1.shift(w).values
            df[f"qy{w}"] = slog(top_y - pd.Series(top_y).shift(w).values)  # YES-bid queue change
            df[f"qn{w}"] = slog(top_n - pd.Series(top_n).shift(w).values)
        for w in (1, 5, 10, 30, 60, 120, 300):
            df[f"dm{w}"] = mid.values - mid.shift(w).values
        dmid1 = np.nan_to_num(mid.diff().values)
        df["mvol60"] = np.sqrt(wsum(dmid1**2, 60) / 60)
        chg = np.where(dmid1 != 0, idx, np.nan)
        df["since_mchg"] = np.log1p(idx - pd.Series(chg).ffill().fillna(idx[0]).values)
        # trades
        tt = tg.get(m.ticker)
        if tt is not None and len(tt):
            ts_ = tt.recv // 1000
            sv = np.where(tt.side == "yes", tt.volume, -tt.volume)
            svs = pd.Series(sv).groupby(ts_.values).sum().reindex(idx, fill_value=0.0).values
            vol = tt.volume.groupby(ts_.values).sum().reindex(idx, fill_value=0.0).values
            cnt = tt.groupby(ts_.values).size().reindex(idx, fill_value=0).values.astype(float)
            lastpx = tt.yes_price.groupby(ts_.values).last().reindex(idx).ffill().values
            tsec = np.where(cnt > 0, idx, np.nan)
        else:
            svs = vol = cnt = np.zeros(len(idx))
            lastpx = np.full(len(idx), np.nan)
            tsec = np.full(len(idx), np.nan)
        prev_top = np.r_[np.nan, np.maximum(top_y, top_n)[:-1]]
        sweep = (vol > prev_top).astype(float)
        for w in (5, 30, 120):
            df[f"flow{w}"] = slog(wsum(svs, w))
            df[f"tcnt{w}"] = np.log1p(wsum(cnt, w))
        df["tsize30"] = np.log1p(wsum(vol, 30) / (wsum(cnt, 30) + 1e-9))
        df["sweeps30"] = wsum(sweep, 30)
        df["lastpx_off"] = lastpx - df.mid.values
        df["since_trade"] = np.log1p(idx - pd.Series(tsec).ffill().fillna(idx[0] - 3600).values)
        # spot link
        f = spot[m.asset].reindex(idx)
        S = np.exp(f.lmid.values)
        vol = f.vol300.clip(lower=1e-6).values
        rem = m.close_s - idx
        zmid = norm.ppf(np.clip(df.mid.values, 0.005, 0.995))
        delta = norm.pdf(zmid) / (vol * np.sqrt(np.maximum(rem - 30, 5)))
        for w in (1, 5, 30):
            df[f"lag{w}"] = df[f"dm{w}"].values - delta * (f.lmid.values - f.lmid.shift(w).values)
        df["rem"], df["frac"] = rem, 1 - rem / (900 if m.is15 else 3600)
        df["lS"], df["vol300"], df["K"], df["close_s"] = f.lmid.values, vol, m.floor_strike, m.close_s
        df["is15"], df["aid"] = m.is15, ASSETS.index(m.asset)
        df["hsin"], df["hcos"] = np.sin(2 * np.pi * (idx % 86400) / 86400), np.cos(2 * np.pi * (idx % 86400) / 86400)
        df["y"], df["ticker"], df["event"], df["asset"] = m.y, m.ticker, m.event_ticker, m.asset
        df["t"] = idx
        out.append(df)
    P = pd.concat(out, ignore_index=True)
    return P


def settlement_avg_parts(P, spot):
    """Known part of the final-60 s average and the number of known seconds, per row."""
    known_sum = np.zeros(len(P))
    k = np.clip(60 - P.rem.values, 0, 60).astype(int)
    for a in ASSETS:
        sel = (P.asset == a).values & (k > 0)
        if not sel.any():
            continue
        lm = spot[a].lmid
        c = pd.Series(np.cumsum(np.exp(lm.values)), lm.index)
        t, close = P.t.values[sel], P.close_s.values[sel]
        start = close - 60
        known_sum[sel] = c.reindex(t).values - c.reindex(start).values
    return known_sum, k


def stage1_prob(P, drift, basis, known_sum, k):
    """P(YES) from spot only: Gaussian on the settlement average, with predicted drift."""
    S = np.exp(P.lS.values) * np.exp(-P.asset.map(basis).values)  # Coinbase -> index level
    rem = P.rem.values
    m_fut = 60 - k
    d_pre = np.clip(rem - 60, 0, None)
    # drift over the time that still matters, from the closest predicted horizon
    mu = np.select([rem >= 120, rem >= 60, rem >= 30, rem >= 10],
                   [drift[120], drift[60], drift[30], drift[10]], drift[10] * rem / 10)
    S_fwd = S * np.exp(mu)
    exp_avg = (known_sum * np.exp(-P.asset.map(basis).values) + m_fut * S_fwd) / 60
    vol = P.vol300.values
    sd = S * vol * np.sqrt(d_pre * (m_fut / 60) ** 2 + (m_fut * (m_fut + 1) * (2 * m_fut + 1) / 6) / 3600)
    sd = np.sqrt(sd**2 + (0.7e-4 * S) ** 2)  # basis noise
    p0 = norm.cdf((exp_avg / np.exp(mu) * np.where(m_fut > 0, 1, 1) - P.K.values) / sd)
    p1 = norm.cdf((exp_avg - P.K.values) / sd)
    return p0, p1


def ladder_feats(P):
    """Hourly only: strike residual vs the event's fitted probit curve; implied/realized vol."""
    h = P[(P.is15 == 0) & P.mid.between(0.03, 0.97)].copy()
    h["z"] = norm.ppf(h.mid)
    h["x"] = (h.lS - np.log(h.K)) / np.sqrt(np.maximum(h.rem - 30, 5))
    key = ["event", "t"]
    g = h.groupby(key)
    st = g.agg(n=("x", "size"), mx=("x", "mean"), mz=("z", "mean"))
    h = h.join(st, on=key)
    h["sxy"], h["sxx"] = (h.x - h.mx) * (h.z - h.mz), (h.x - h.mx) ** 2
    st = st.join(h.groupby(key)[["sxy", "sxx"]].sum())
    st["b"] = st.sxy / st.sxx
    st["a"] = st.mz - st.b * st.mx
    h = h.drop(columns=["sxy", "sxx"]).join(st[["a", "b"]], on=key)
    ok = (h.n >= 3) & (h.b > 0)
    res = pd.DataFrame({"lad_resid": np.where(ok, h.z - (h.a + h.b * h.x), np.nan),
                        "lad_ivr": np.where(ok, np.log((1 / h.b) / h.vol300), np.nan)}, index=h.index)
    return res


S2_SIGNED = (["bimb1", "bimb3", "bimb10", "micro_off", "dimb5", "dimb30", "lastpx_off", "lag1", "lag5", "lag30",
              "s1gap", "lad_resid"] + [f"dm{w}" for w in (1, 5, 10, 30, 60, 120, 300)]
             + [f"flow{w}" for w in (5, 30, 120)])
S2_SWAP = [("qy5", "qn5"), ("qy30", "qn30")]  # YES-side queue <-> NO-side queue under the mirror
S2_FEATS = (S2_SIGNED + [a for a, _ in S2_SWAP] + [b for _, b in S2_SWAP]
            + ["spr", "top_share", "log_depth", "upd5", "upd30", "mvol60", "since_mchg", "tcnt5", "tcnt30",
               "tcnt120", "tsize30", "sweeps30", "since_trade", "lad_ivr", "rem", "frac", "is15", "aid",
               "s1abs"])


def mirror2(d):
    m = d.copy()
    m["mid"] = 1 - m.mid
    for c in S2_SIGNED:
        m[c] = -m[c]
    for a, b in S2_SWAP:
        m[a], m[b] = d[b].values, d[a].values
    m["y"] = 1 - m.y
    return pd.concat([d, m], ignore_index=True)


def fit_stage2(d):
    t = mirror2(d)
    w = 1.0 / t.groupby("ticker").t.transform("size")
    clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.02, num_leaves=15, min_child_samples=4000,
                             subsample=0.7, subsample_freq=1, colsample_bytree=0.6, reg_lambda=50, verbose=-1)
    clf.fit(t[S2_FEATS], t.y, sample_weight=w, init_score=logit(t.mid))
    return clf


def stage2_prob(clf, d):
    return 1 / (1 + np.exp(-(clf.predict(d[S2_FEATS], raw_score=True) + logit(d.mid.values))))


def brier(d, p):
    w = 1.0 / d.groupby("ticker").t.transform("size")
    return float(np.sum(w * (p - d.y) ** 2) / w.sum())


def entries(d, p, margin):
    eY, eN = p - d.ya.values - FEE, (1 - p) - d.na.values - FEE
    edge = np.maximum(eY, eN)
    x = d.assign(edge=edge, yes=eY >= eN)[edge > margin].sort_values(["ticker", "t"]).groupby("ticker").head(1)
    x["px"] = np.where(x.yes, x.ya, x.na)
    x["win"] = np.where(x.yes, x.y, 1 - x.y)
    x["pnl"] = x.win - x.px - FEE
    return x


def summary(x, label, margin):
    if len(x) == 0:
        return {"set": label, "margin": margin, "trades": 0}
    lo, hi = mm.event_ci(x, "pnl")
    return {"set": label, "margin": margin, "trades": len(x), "events": x.event.nunique(), "win": x.win.mean(),
            "px": x.px.mean(), "pred_edge": x.edge.mean(), "pnl": x.pnl.mean(), "ci_lo": lo, "ci_hi": hi,
            "total": x.pnl.sum()}


def build(src):
    cache = OUT / f"panel_{src}.parquet"
    spot = spot_frame(src)
    if cache.exists():
        return pd.read_parquet(cache), spot
    print(f"building {src} panel", flush=True)
    P = kalshi_panel(src, spot)
    lad = ladder_feats(P)
    P = P.join(lad)
    P["known_sum"], P["k_known"] = settlement_avg_parts(P, spot)
    P = P[P.ya.between(0.01, 0.99) & P.na.between(0.01, 0.99) & (P.spr > 0) & (P.spr <= 0.05)
          & P.mid.between(0.05, 0.95) & (P.rem >= 5) & P.lS.notna() & P.vol300.notna()]
    P.to_parquet(cache)
    return P, spot


def main():
    pd.set_option("display.width", 230)
    OUT.mkdir(parents=True, exist_ok=True)
    Lp, Ls = build("laptop")
    Tp, Ts = build("pi")
    t_cut = Lp.t.min() + 0.8 * (Lp.t.max() - Lp.t.min())
    print(f"panel rows: laptop {len(Lp):,} ({Lp.ticker.nunique()} contracts), pi {len(Tp):,} ({Tp.ticker.nunique()} contracts)")

    # ---------------- stage 1: spot drift ----------------
    r_tr = s1_rows(Ls, t_hi=t_cut - 300, t_lo=0)
    r_va = s1_rows(Ls, t_lo=t_cut, t_hi=10**12)
    r_te = s1_rows(Ts)
    s1 = fit_stage1(r_tr)
    print("\n=== stage 1: predicted vs realized Coinbase move (corr), out of sample ===")
    for name, r in [("validation", r_va), ("TEST pi", r_te)]:
        pr = stage1_drift(s1, r)
        print(f"  {name}: " + ", ".join(
            f"{h}s {np.corrcoef(pr[h][r[f'fut{h}'].notna()], r[f'fut{h}'].dropna())[0,1]:+.3f}" for h in HZ))
    imp = pd.Series(s1[30].booster_.feature_importance("gain"), S1_FEATS).sort_values(ascending=False)
    print("  top 30 s drivers:", ", ".join(f"{k} {v/imp.sum():.0%}" for k, v in imp.head(8).items()))

    # basis Coinbase -> index from laptop settlements only
    st = pd.read_parquet(mm.SOURCES["laptop"] / "settlements.parquet").drop_duplicates("event_ticker")
    st["close_s"] = pd.to_datetime(st.close_time).astype("int64") // 10**9
    st["asset"] = st.ticker.str.extract(r"KX(BTC|ETH|SOL)")[0]
    basis = {}
    for a in ASSETS:
        e = st[st.asset == a]
        lm = Ls[a].lmid
        cb60 = [np.exp(lm.loc[c - 60:c - 1]).mean() for c in e.close_s]
        basis[a] = float(np.nanmean(np.log(np.array(cb60) / e.expiration_value.astype(float).values)))
    print("  basis (log, Coinbase vs settlement):", {k: f"{v*1e4:+.2f}bp" for k, v in basis.items()})

    def attach_s1(P, spot_rows_by_src, models):
        dr = {}
        for a in ASSETS:
            r = spot_rows_by_src[a].copy()
            r["aid"] = ASSETS.index(a)
            r["hsin"], r["hcos"] = np.sin(2 * np.pi * (r.index % 86400) / 86400), np.cos(2 * np.pi * (r.index % 86400) / 86400)
            pr = stage1_drift(models, r)
            dr[a] = pd.DataFrame(pr, index=r.index)
        drift = {h: np.zeros(len(P)) for h in HZ}
        for a in ASSETS:
            sel = (P.asset == a).values
            g = dr[a].reindex(P.t.values[sel])
            for h in HZ:
                drift[h][sel] = g[h].values
        drift = {h: np.nan_to_num(v) for h, v in drift.items()}
        p0, p1 = stage1_prob(P, drift, basis, P.known_sum.values, P.k_known.values)
        P = P.assign(p0=p0, p1=p1)
        P["s1gap"] = logit(P.p1.values) - logit(P.mid.values)
        P["s1abs"] = np.abs(P.s1gap)
        return P

    L_tr, L_va = Lp[Lp.t < t_cut - 300].copy(), Lp[Lp.t >= t_cut].copy()
    L_tr, L_va = attach_s1(L_tr, Ls, s1), attach_s1(L_va, Ls, s1)

    # ---------------- stage 2: validation round ----------------
    s2 = fit_stage2(L_tr)
    L_va["p2"] = stage2_prob(s2, L_va)
    print("\n=== validation (last 20% of laptop night) ===")
    print(f"  Brier: market {brier(L_va, L_va.mid.values):.4f} | spot-only p0 {brier(L_va, L_va.p0.values):.4f} | "
          f"stage 1 {brier(L_va, L_va.p1.values):.4f} | stage 2 {brier(L_va, L_va.p2.values):.4f}")
    rows = [summary(entries(L_va, L_va.p2.values, m), "validation", m) for m in (0.0, 0.01, 0.02, 0.03, 0.05, 0.08)]
    v = pd.DataFrame(rows)
    print(v.round(4).to_string(index=False))
    ok = v[v.trades >= 15]
    best = float(ok.sort_values("pnl").iloc[-1].margin) if len(ok) else 0.03
    print(f"  validation-chosen margin: {best}")

    # ---------------- refit on the whole laptop night, test on the Pi night ----------------
    s1_full = fit_stage1(s1_rows(Ls))
    L_all = attach_s1(Lp.copy(), Ls, s1_full)
    s2_full = fit_stage2(L_all)
    T = attach_s1(Tp.copy(), Ts, s1_full)
    T["p2"] = stage2_prob(s2_full, T)
    imp = pd.Series(s2_full.booster_.feature_importance("gain"), S2_FEATS).sort_values(ascending=False)
    print("\n  stage 2 top drivers:", ", ".join(f"{k} {v/imp.sum():.0%}" for k, v in imp.head(10).items()))
    print("\n=== TEST: Pi night (never used for any fit or choice) ===")
    for nm, sub in [("all", slice(None)), ("15m", T.is15 == 1), ("hourly", T.is15 == 0)]:
        d = T[sub] if nm != "all" else T
        print(f"  {nm:6s} Brier: market {brier(d, d.mid.values):.4f} | spot-only p0 {brier(d, d.p0.values):.4f} | "
              f"stage 1 {brier(d, d.p1.values):.4f} | stage 2 {brier(d, d.p2.values):.4f}   ({d.ticker.nunique()} contracts)")
    rows = [summary(entries(T, T.p2.values, m), "TEST pi", m) for m in (0.0, 0.01, 0.02, 0.03, 0.05, 0.08)]
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    x = entries(T, T.p2.values, best)
    print(f"\n  chosen margin {best}: by type ->",
          {nm: (len(g), round(g.pnl.mean(), 4)) for nm, g in x.groupby(np.where(x.is15 == 1, "15m", "hourly"))})
    print("  by side ->", {nm: (len(g), round(g.pnl.mean(), 4)) for nm, g in x.groupby(np.where(x.yes, "YES", "NO"))})
    # night drift check: how did YES do overall vs its price on the test night?
    first = T.sort_values("t").groupby("ticker").head(1)
    print(f"  test night: YES settled {first.y.mean():.3f} vs avg first mid {first.mid.mean():.3f} "
          f"(always-buy-YES at ask: {(first.y - first.ya - FEE).mean():+.4f}/contract, "
          f"always-NO: {((1 - first.y) - first.na - FEE).mean():+.4f})")
    T.to_parquet(OUT / "test_scored.parquet")


if __name__ == "__main__":
    main()
