"""Swing trading Kalshi crypto contracts with per-coin, per-interval models.

Six model families: {BTC, ETH, SOL} x {15-minute, hourly}. Each predicts the change in the
contract's mid over H in (10, 30, 60, 120, 300) s from the tick features built by
tick_model.py (Webull book, Kalshi flow, mid dynamics, Kalshi-vs-spot lag, hourly ladder
fit) plus sliding-window Coinbase features (returns, flow imbalance, intensity, range,
jumps, other coins' moves). Mirror-augmented (YES<->NO) so a night's drift is not learned.

Trading (one open position per contract at a time, re-entry allowed after exit):
  enter when |prediction| > threshold: buy YES at the ask if up, buy NO at the NO ask if
  down; fill at the visible price at decision time; $0.02 fee.
  exit modes, each paying another $0.02:
    "bid":  sell at the visible bid H seconds later (always fills).
    "rest": post a sell at the entry-time ask right away; fills are simulated from real
            trades with queue position (round2.maker_fill); if unfilled after H seconds,
            sell at the bid then.
  Positions are never held into the last 15 s; a position still open then is sold at the bid.
Selection per family on validation (last 20% of the laptop night): horizon, threshold and
exit mode maximizing total P&L with >= 20 trades, else that family does not trade.
Models are then refit on the whole laptop night and tested once on the Pi night.
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import micro_model as mm  # noqa: E402
import round2 as r2  # noqa: E402
import tick_model as tm  # noqa: E402

OUT = mm.OUT / "swing"
FEE = 0.02
HS = (10, 30, 60, 120, 300)
THRS = (0.02, 0.03, 0.04, 0.05, 0.07, 0.10)
SPOT = ([f"ret{w}" for w in (1, 5, 10, 30, 60, 300)] + [f"ofi{w}" for w in (5, 30, 120)]
        + ["intens30", "vrel30", "rng60", "jump10", "top_imb", "x0_ret1", "x0_ret5", "x1_ret1", "x1_ret5"])
SPOT_SIGNED = [c for c in SPOT if not c.startswith(("intens", "vrel", "rng", "jump"))]
K_FEATS = [c for c in tm.S2_FEATS if c not in ("s1gap", "s1abs", "is15", "aid")] + ["mid"]
FEATS = K_FEATS + ["sp_" + c for c in SPOT]
SIGNED = [c for c in tm.S2_SIGNED if c not in ("s1gap",)] + ["sp_" + c for c in SPOT_SIGNED]


def panel(src):
    P = pd.read_parquet(tm.OUT / f"panel_{src}.parquet")
    spot = tm.spot_frame(src)
    for c in SPOT:
        P["sp_" + c] = np.nan
    for a in tm.ASSETS:
        sel = (P.asset == a).values
        g = spot[a].reindex(P.t.values[sel])
        for c in SPOT:
            P.loc[sel, "sp_" + c] = g[c].values
    # future mids / bids from the panel itself (same contract, H seconds later)
    key = P.set_index(["ticker", "t"])
    for h in HS:
        k = pd.MultiIndex.from_arrays([P.ticker.values, P.t.values + h])
        P[f"y{h}"] = key.mid.reindex(k).values - P.mid.values
    P["family"] = P.asset + np.where(P.is15 == 1, "-15m", "-1h")
    return P


def fit(d, h):
    t = d.dropna(subset=[f"y{h}"])
    m = t.copy()
    m["mid"] = 1 - m.mid
    for c in SIGNED:
        m[c] = -m[c]
    for a, b in tm.S2_SWAP:
        m[a], m[b] = t[b].values, t[a].values
    X = pd.concat([t[FEATS], m[FEATS]], ignore_index=True)
    y = np.r_[t[f"y{h}"].values, -t[f"y{h}"].values]
    w = np.r_[1.0 / t.groupby("ticker").t.transform("size").values] * 1000
    return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=800,
                             subsample=0.7, subsample_freq=1, colsample_bytree=0.6, reg_lambda=30,
                             verbose=-1).fit(X, y, sample_weight=np.r_[w, w])


def simulate(d, pred, thr, h, mode, bk, tk):
    """Sequential per-contract swing simulation; returns one row per round trip."""
    out = []
    d = d.assign(pred=pred)
    for ticker, g in d.groupby("ticker", sort=False):
        g = g.sort_values("t")
        book = bk.get(ticker)
        if book is None:
            continue
        ticks = tk.get(ticker, pd.DataFrame(columns=["s", "side", "yes_price", "volume"]))
        busy_until = -1
        close_s = int(g.close_s.iloc[0])
        for r in g.itertuples():
            if r.t <= busy_until or abs(r.pred) <= thr or r.rem <= 15 + 1:
                continue
            side = 1 if r.pred > 0 else -1
            buy = r.ya if side > 0 else r.na
            t_exit = min(r.t + h, close_s - 15)
            sell, how = None, "bid"
            if mode == "rest":
                ask_px = r.ya if side > 0 else r.na  # our contract's current ask
                # selling our YES at ask_px == resting NO bid at 1-ask_px; reuse the bid-queue model
                b0 = ask_px if side > 0 else 1 - ask_px
                f = r2.maker_fill(-side, r.t, b0, book, ticks, t_exit - r.t)
                if f is not None and f <= t_exit:
                    sell, how, t_exit = ask_px, "rest", f
            if sell is None:
                row = book.reindex([t_exit]).iloc[0]
                if not np.isfinite(row.yb):
                    continue
                sell = row.yb if side > 0 else 1 - row.ya
            out.append(dict(ticker=ticker, event=r.event, t=r.t, side=side, buy=buy, sell=sell, how=how,
                            hold=t_exit - r.t, pnl=sell - buy - 2 * FEE))
            busy_until = t_exit
    return pd.DataFrame(out)


def summarize(x):
    if len(x) == 0:
        return dict(trades=0, pnl=np.nan, total=0.0, ci_lo=np.nan, ci_hi=np.nan, rest_fill=np.nan, hold=np.nan)
    lo, hi = mm.event_ci(x, "pnl")
    return dict(trades=len(x), pnl=x.pnl.mean(), total=x.pnl.sum(), ci_lo=lo, ci_hi=hi,
                rest_fill=(x.how == "rest").mean(), hold=x.hold.median(), gross=(x.sell - x.buy).mean())


def main():
    pd.set_option("display.width", 230)
    OUT.mkdir(parents=True, exist_ok=True)
    L, T = panel("laptop"), panel("pi")
    t_cut = L.t.min() + 0.8 * (L.t.max() - L.t.min())
    bk_L, tk_L = r2.books("laptop", L.ticker.unique()), r2.ticks("laptop", L.ticker.unique())
    bk_T, tk_T = r2.books("pi", T.ticker.unique()), r2.ticks("pi", T.ticker.unique())
    for b in (bk_L, bk_T):
        for k in b:
            b[k] = b[k].assign(yb=b[k].yb, ya=b[k].ya)

    print("=== prediction quality per family (corr of predicted vs realized mid change) ===")
    choice, rows = {}, []
    for fam in sorted(L.family.unique()):
        Lf = L[L.family == fam]
        tr, va = Lf[Lf.t < t_cut - max(HS)], Lf[Lf.t >= t_cut]
        Tf = T[T.family == fam]
        line = []
        best = None
        for h in HS:
            if tr[f"y{h}"].notna().sum() < 5000 or va[f"y{h}"].notna().sum() < 1000:
                continue
            m = fit(tr, h)
            pv = m.predict(va[FEATS])
            ok = va[f"y{h}"].notna()
            line.append(f"{h}s {np.corrcoef(pv[ok], va[f'y{h}'][ok])[0,1]:+.2f}")
            for thr in THRS:
                for mode in ("bid", "rest"):
                    s = summarize(simulate(va, pv, thr, h, mode, bk_L, tk_L))
                    rows.append(dict(family=fam, h=h, thr=thr, mode=mode, set="valid", **s))
                    if s["trades"] >= 20 and (best is None or s["total"] > best[3]):
                        best = (h, thr, mode, s["total"])
        print(f"  {fam:8s} valid corr: {', '.join(line)}   ({tr.ticker.nunique()} train contracts)")
        choice[fam] = best

    print("\n=== validation-chosen setting per family -> refit on the whole laptop night -> TEST on Pi ===")
    res = []
    allx = []
    for fam, best in choice.items():
        Lf, Tf = L[L.family == fam], T[T.family == fam]
        if best is None or best[3] <= 0:
            res.append(dict(family=fam, chosen="no trading (nothing positive on validation)"))
            continue
        h, thr, mode, vtot = best
        m = fit(Lf, h)
        pt = m.predict(Tf[FEATS])
        ok = Tf[f"y{h}"].notna()
        x = simulate(Tf, pt, thr, h, mode, bk_T, tk_T)
        allx.append(x.assign(family=fam))
        s = summarize(x)
        res.append(dict(family=fam, chosen=f"H={h}s thr={thr:.2f} exit={mode}", valid_total=round(vtot, 2),
                        test_corr=round(np.corrcoef(pt[ok], Tf[f'y{h}'][ok])[0, 1], 3), **s))
    print(pd.DataFrame(res).round(4).to_string(index=False))
    if allx:
        x = pd.concat(allx)
        s = summarize(x)
        print(f"\n  ALL traded families on TEST: {s['trades']} round trips, P&L/trade {s['pnl']:+.4f} "
              f"[{s['ci_lo']:+.4f}, {s['ci_hi']:+.4f}], gross move captured {s['gross']:+.4f}, total {s['total']:+.2f}")

    v = pd.DataFrame(rows)
    v.to_csv(OUT / "validation_grid.csv", index=False)
    best_rows = v[v.trades >= 20].sort_values("total", ascending=False).groupby("family").head(3)
    print("\n  top validation settings per family (for reference):")
    print(best_rows[["family", "h", "thr", "mode", "trades", "pnl", "gross", "total", "rest_fill"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
