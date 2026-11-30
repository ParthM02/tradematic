"""Preliminary short-horizon model on recorded Webull books + Coinbase ticks.

Question: can order-book, flow and spot features predict the Kalshi mid over the next
30 s / 120 s well enough to beat the ask + $0.02 fee?

Causality: everything is aligned on local receive time (recv). At decision second t the
model sees only messages received at or before t. Fills: per the user's assumption, at the
ask in the latest received book at t (no added delay). Targets use the latest book at
t+H. Hold-to-settlement P&L uses the official result.

Split: train = laptop recording (2026-11-17 03:36-17:06 UTC); its last 20% (by time) is
validation for choosing the trading threshold; test = Pi recording (2026-11-18 00-07 UTC),
untouched until the final evaluation.
"""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {"laptop": ROOT / "data/recorder/parquet", "pi": ROOT / "data/pi_kaggle/parquet"}
OUT = ROOT / "research/artifacts/live"
FEE = 0.02
H = (30, 120)


def spot_series(d):
    cb = pd.read_parquet(d / "cb_ticker.parquet", columns=["product", "recv", "bid", "ask"])
    out = {}
    for prod, g in cb.groupby("product"):
        s = np.log((g.bid + g.ask) / 2).groupby(g.recv // 1000).last()
        s = s.reindex(np.arange(s.index.min(), s.index.max() + 1)).ffill()
        lr = s.diff()
        sig = np.sqrt((lr**2).rolling(300, min_periods=120).mean())  # per-second log vol
        out[prod.split("-")[0]] = (s, sig)
    return out


def contract_panel(src):
    d = SOURCES[src]
    st = pd.read_parquet(d / "settlements.parquet")
    st = st[st.type == "settlement"].drop_duplicates("ticker")
    st["close_s"] = pd.to_datetime(st.close_time).astype("int64") // 10**9
    st["y"] = (st.result == "yes").astype(int)
    st["asset"] = st.ticker.str.extract(r"KX(BTC|ETH|SOL)")[0]
    st["is15"] = st.ticker.str.contains("15M").astype(int)
    q = pd.read_parquet(d / "wb_quote.parquet",
                        columns=["symbol", "recv", "yes_bid", "yes_bid_sz", "no_bid", "no_bid_sz",
                                 "yes_depth5", "no_depth5"])
    tk = pd.read_parquet(d / "wb_tick.parquet", columns=["symbol", "recv", "volume", "side", "trade_id"])
    tk = tk.drop_duplicates("trade_id")
    tk["sv"] = np.where(tk.side == "yes", tk.volume, -tk.volume)
    spot = spot_series(d)
    qg, tg = dict(tuple(q.groupby("symbol"))), dict(tuple(tk.groupby("symbol")))
    rows = []
    for _, m in st.iterrows():
        if m.ticker not in qg or m.asset not in spot:
            continue
        g = qg[m.ticker].sort_values("recv")
        g = g[g.yes_bid.notna() & g.no_bid.notna()]
        if len(g) < 50:
            continue
        sec = g.groupby(g.recv // 1000).last()
        t = np.arange(sec.index.min() + 31, m.close_s)  # decision seconds
        # as-of: latest book received at or before the end of second t
        b = sec.reindex(np.arange(sec.index.min(), m.close_s + 1)).ffill()
        B = b.reindex(t)
        ya, yb = 1 - B.no_bid.values, B.yes_bid.values
        mid = (ya + yb) / 2
        df = pd.DataFrame({"t": t, "mid": mid, "spr": ya - yb, "ya": ya, "na": 1 - yb})
        ys, ns = B.yes_bid_sz.values, B.no_bid_sz.values
        df["imb1"] = (ys - ns) / (ys + ns)
        df["imb5"] = ((B.yes_depth5 - B.no_depth5) / (B.yes_depth5 + B.no_depth5)).values
        micro = (yb * ns + ya * ys) / (ys + ns)
        df["micro_off"] = (micro - mid) / np.maximum(ya - yb, 0.01)
        df["log_top"] = np.log1p(ys + ns)
        mids = pd.Series((1 - b.no_bid.values + b.yes_bid.values) / 2, index=b.index)
        for L in (1, 5, 30):
            df[f"dm{L}"] = (mids.reindex(t).values - mids.reindex(t - L).values)
        # Kalshi taker flow (signed contracts), by receive time
        if m.ticker in tg:
            f = tg[m.ticker].groupby(tg[m.ticker].recv // 1000).sv.sum()
            f = f.reindex(np.arange(t[0] - 30, t[-1] + 1), fill_value=0.0)
            cs = f.cumsum()
            for L in (5, 30):
                df[f"flow{L}"] = np.sign(cs.reindex(t).values - cs.reindex(t - L).values) * np.log1p(
                    np.abs(cs.reindex(t).values - cs.reindex(t - L).values))
        else:
            df["flow5"] = df["flow30"] = 0.0
        s, sig = spot[m.asset]
        S, SG = s.reindex(t).values, sig.reindex(t).values
        tau = np.maximum(m.close_s - t - 30, 5)
        zmid = norm.ppf(np.clip(mid, 0.005, 0.995))
        delta = norm.pdf(zmid) / (SG * np.sqrt(tau))  # d(mid)/d(log S), market-implied
        for L in (1, 5, 30):
            df[f"sp{L}"] = delta * (S - s.reindex(t - L).values)
        df["zgap"] = (S - np.log(m.floor_strike)) / (SG * np.sqrt(tau)) - zmid  # spot model vs market, in z
        df["logvol"] = np.log(SG)
        df["rem"] = m.close_s - t
        df["is15"], df["aid"] = m.is15, {"BTC": 0, "ETH": 1, "SOL": 2}[m.asset]
        for h in H:
            df[f"y{h}"] = mids.reindex(t + h).values - mid
        df["y_set"] = m.y
        df["ticker"], df["event"], df["src"] = m.ticker, m.event_ticker, src
        rows.append(df)
    P = pd.concat(rows, ignore_index=True)
    keep = (P.mid.between(0.10, 0.90) & (P.spr > 0) & (P.spr <= 0.05) & (P.rem > max(H) + 10)
            & P.zgap.notna() & np.isfinite(P.zgap))
    return P[keep].reset_index(drop=True)


FEATS = ["mid", "spr", "imb1", "imb5", "micro_off", "log_top", "dm1", "dm5", "dm30", "flow5", "flow30",
         "sp1", "sp5", "sp30", "zgap", "logvol", "rem", "is15", "aid"]


SIGNED = ["imb1", "imb5", "micro_off", "dm1", "dm5", "dm30", "flow5", "flow30", "sp1", "sp5", "sp30", "zgap"]


def mirror(d, target):
    """YES<->NO swap: mid -> 1-mid, every directional feature and the target negated.

    Training on both copies makes the model direction-neutral, so it cannot learn the
    training night's overall drift (e.g. "YES fell overnight") as if it were a signal.
    """
    m = d.copy()
    m["mid"] = 1 - m["mid"]
    for c in SIGNED + [target]:
        m[c] = -m[c]
    return pd.concat([d, m], ignore_index=True)


class Linear:
    """Standardized ridge regression on the same features (with mirror augmentation)."""

    def fit(self, X, y, lam=100.0):
        self.mu, self.sd = X.mean(), X.std().replace(0, 1)
        Z = ((X - self.mu) / self.sd).values
        self.b = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y.values - y.mean()))
        self.c = y.mean()
        return self

    def predict(self, X):
        return ((X - self.mu) / self.sd).values @ self.b + self.c


def fit(train, target):
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=2000,
                          subsample=0.7, subsample_freq=1, colsample_bytree=0.8, reg_lambda=50, verbose=-1)
    t = mirror(train, target)
    m.fit(t[FEATS], t[target])
    lin = Linear().fit(t[FEATS], t[target])
    return m, lin


def trades(d, pred, thr, gap=60):
    """Signal-driven entries at the ask; at most one entry per contract per `gap` seconds."""
    side = np.where(pred > thr, 1, np.where(pred < -thr, -1, 0))
    x = d.assign(side=side, pred=pred)[side != 0].sort_values(["ticker", "t"])
    keep, last = [], {}
    for i, tk, t in zip(x.index, x.ticker, x.t):
        if t - last.get(tk, -10**9) >= gap:
            keep.append(i)
            last[tk] = t
    x = x.loc[keep]
    px = np.where(x.side > 0, x.ya, x.na)
    x["mark120"] = np.where(x.side > 0, x.mid + x.y120, 1 - x.mid - x.y120) - px  # before fee, no exit
    x["pnl_set"] = np.where(x.side > 0, x.y_set, 1 - x.y_set) - px - FEE
    x["px"] = px
    return x


def event_ci(x, col, B=2000, seed=0):
    ev = x.groupby("event")[col].agg(["sum", "size"])
    if len(ev) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ev), (B, len(ev)))
    m = ev["sum"].values[idx].sum(1) / ev["size"].values[idx].sum(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    pd.set_option("display.width", 220)
    OUT.mkdir(parents=True, exist_ok=True)
    L, T = contract_panel("laptop"), contract_panel("pi")
    L.to_parquet(OUT / "micro_panel_laptop.parquet")
    T.to_parquet(OUT / "micro_panel_pi.parquet")
    cut = L.t.quantile(0.8)
    tr, va = L[L.t < cut - max(H)], L[L.t >= cut]
    print(f"rows: train {len(tr):,} ({tr.ticker.nunique()} contracts), valid {len(va):,}, "
          f"test {len(T):,} ({T.ticker.nunique()} contracts, {T.event.nunique()} events)")
    for h in H:
        tgt = f"y{h}"
        trh, vah, teh = (x.dropna(subset=[tgt]) for x in (tr, va, T))
        m, lin = fit(trh, tgt)
        mt = mirror(trh, tgt)
        base = Linear().fit(mt[["imb1", "micro_off"]], mt[tgt])
        print(f"\n=== target: mid change over {h}s (cents) ===")
        for name, d in [("valid", vah), ("test", teh)]:
            p = m.predict(d[FEATS])
            pl = lin.predict(d[FEATS])
            pb = base.predict(d[["imb1", "micro_off"]])

            def r2(pred, d=d):
                return 1 - ((d[tgt] - pred) ** 2).mean() / (d[tgt] ** 2).mean()

            print(f"  {name}: corr tree {np.corrcoef(p, d[tgt])[0,1]:+.3f} / linear {np.corrcoef(pl, d[tgt])[0,1]:+.3f}"
                  f" / book-only {np.corrcoef(pb, d[tgt])[0,1]:+.3f};  R2 vs zero: tree {r2(p):+.4f}, linear {r2(pl):+.4f}, "
                  f"book {r2(pb):+.4f};  |move| {100*d[tgt].abs().mean():.2f}c, pred sd {100*p.std():.2f}c")
            for nm, sub in [("15m", d.is15 == 1), ("hourly", d.is15 == 0)]:
                if sub.sum() > 1000:
                    print(f"     {nm}: corr {np.corrcoef(p[sub.values], d[tgt][sub])[0,1]:+.3f}")
        imp = pd.Series(m.booster_.feature_importance("gain"), FEATS).sort_values(ascending=False)
        print("  top features (gain share):", ", ".join(f"{k} {v/imp.sum():.0%}" for k, v in imp.head(6).items()))
        if h != 120:
            continue
        # trading: thresholds from validation (cents of predicted move), evaluated once on test
        print("\n  trading on predicted 120s move; fill at current ask, $0.02 fee, hold to settlement")
        res = []
        pv, pt = m.predict(vah[FEATS]), m.predict(teh[FEATS])
        for thr in (0.01, 0.015, 0.02, 0.03, 0.04, 0.05):
            for name, d, p in [("valid", vah, pv), ("test", teh, pt)]:
                x = trades(d, p, thr)
                if len(x) == 0:
                    res.append(dict(set=name, thr=thr, trades=0))
                    continue
                lo, hi = event_ci(x, "pnl_set")
                res.append(dict(set=name, thr=thr, trades=len(x), events=x.event.nunique(),
                                pred=np.abs(x.pred).mean(), mark120=x.mark120.mean(), px=x.px.mean(),
                                pnl_settle=x.pnl_set.mean(), ci_lo=lo, ci_hi=hi, total=x.pnl_set.sum()))
        r = pd.DataFrame(res)
        print(r.round(4).to_string(index=False))
        v = r[(r.set == "valid") & (r.trades >= 30)]
        if len(v):
            best = v.sort_values("pnl_settle").iloc[-1].thr
            row = r[(r.set == "test") & (r.thr == best)].iloc[0]
            print(f"\n  validation-chosen threshold {best:.3f} -> TEST: {int(row.trades)} trades, "
                  f"settle P&L/trade {row.pnl_settle:+.4f} [{row.ci_lo:+.4f}, {row.ci_hi:+.4f}], "
                  f"120s markout before fee {row.mark120:+.4f}")


if __name__ == "__main__":
    main()
