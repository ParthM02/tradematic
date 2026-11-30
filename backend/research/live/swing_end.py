"""End-of-contract swing trading in uncertain markets.

Regime: last `REM` seconds of a contract with mid in [0.30, 0.70]. Inside it, typical mid
moves are 8-10 c in 10 s and 15-17 c in 30 s (vs 2-4 c earlier), so a 4 c fee round trip
is small relative to the swings; the question is direction.

Models predict the mid change over H in (10, 30, 60) s, trained only on regime rows:
  per-family  {BTC, ETH, SOL} x {15m, 1h}
  pooled      all coins together, one model per interval (15m, 1h)
Features: swing.FEATS (book, flow, mid dynamics, Kalshi-vs-spot lag, ladder fit, spot
sliding windows). Mirror-augmented.

Execution (fee $0.02 per buy and per sell; fills at the visible price at decision time):
  entry  taker: buy at the ask             | maker: rest a bid at the best bid for <= 5 s,
                                             fill by queue position (round2.maker_fill)
  exit   bid:   sell at the bid H s later  | rest: post a sell at the entry-time ask, fill by
                                             queue position; sell at the bid at H if unfilled
  never hold into the last 15 s. One position per contract at a time.

Selection without peeking: 4 contiguous time folds over the laptop night; each fold is
predicted by models trained on the other three (300 s gaps). Horizon, threshold, entry and
exit are chosen on these out-of-fold predictions (>= 25 round trips). Then models are refit
on the whole laptop night and the chosen settings are run once on the Pi night.
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import micro_model as mm  # noqa: E402
import round2 as r2  # noqa: E402
import swing as sw  # noqa: E402
import tick_model as tm  # noqa: E402

OUT = mm.OUT / "swing_end"
FEE = 0.02
REM = 300
HS = (10, 30, 60)
THRS = (0.0, 0.02, 0.04, 0.06, 0.08)
ENTRY_TTL = 5


def regime(P):
    P = P[(P.rem <= REM) & P.mid.between(0.30, 0.70)].copy()
    P["family"] = P.asset + np.where(P.is15 == 1, "-15m", "-1h")
    P["pool"] = np.where(P.is15 == 1, "ALL-15m", "ALL-1h")
    return P


def fit(d, h):
    t = d.dropna(subset=[f"y{h}"])
    m = t.copy()
    m["mid"] = 1 - m.mid
    for c in sw.SIGNED:
        m[c] = -m[c]
    for a, b in tm.S2_SWAP:
        m[a], m[b] = t[b].values, t[a].values
    X = pd.concat([t[sw.FEATS], m[sw.FEATS]], ignore_index=True)
    y = np.r_[t[f"y{h}"].values, -t[f"y{h}"].values]
    w = 1000.0 / t.groupby("ticker").t.transform("size").values
    return lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=300,
                             subsample=0.7, subsample_freq=1, colsample_bytree=0.6, reg_lambda=30,
                             verbose=-1).fit(X, y, sample_weight=np.r_[w, w])


def oof(d, h, folds=4, gap=300):
    """Out-of-fold predictions over contiguous time folds."""
    edges = np.quantile(d.t, np.linspace(0, 1, folds + 1))
    pred = np.full(len(d), np.nan)
    for i in range(folds):
        lo, hi = edges[i], edges[i + 1] + (1 if i == folds - 1 else 0)
        test = (d.t >= lo) & (d.t < hi)
        train = (d.t < lo - gap) | (d.t >= hi + gap)
        tr = d[train]
        if tr[f"y{h}"].notna().sum() < 2000 or test.sum() == 0:
            continue
        pred[test.values] = fit(tr, h).predict(d.loc[test, sw.FEATS])
    return pred


def simulate(d, pred, thr, h, entry, exit_, bk, tk):
    out = []
    d = d.assign(pred=pred)
    d = d[np.isfinite(d.pred)]
    for ticker, g in d.groupby("ticker", sort=False):
        book = bk.get(ticker)
        if book is None:
            continue
        ticks = tk.get(ticker, pd.DataFrame(columns=["s", "side", "yes_price", "volume"]))
        close_s = int(g.close_s.iloc[0])
        busy = -1
        for r in g.sort_values("t").itertuples():
            if r.t <= busy or abs(r.pred) <= thr or r.rem <= 20:
                continue
            side = 1 if r.pred > 0 else -1
            t_in = r.t
            if entry == "taker":
                buy = r.ya if side > 0 else r.na
            else:  # rest a bid at the current best bid for our side
                b0 = book.yb.get(r.t, np.nan) if side > 0 else book.ya.get(r.t, np.nan)
                if not np.isfinite(b0):
                    continue
                f = r2.maker_fill(side, r.t, b0, book, ticks, ENTRY_TTL)
                if f is None:
                    busy = r.t + ENTRY_TTL  # order was live; no new signal while resting
                    continue
                t_in, buy = f, (b0 if side > 0 else 1 - b0)
            t_exit = min(t_in + h, close_s - 15)
            if t_exit <= t_in:
                continue
            sell, how = None, "bid"
            if exit_ == "rest":
                row = book.reindex([t_in]).iloc[0]
                ask_px = row.ya if side > 0 else 1 - row.yb
                b0 = ask_px if side > 0 else 1 - ask_px
                f = r2.maker_fill(-side, t_in, b0, book, ticks, t_exit - t_in)
                if f is not None and f <= t_exit:
                    sell, how, t_exit = ask_px, "rest", f
            if sell is None:
                row = book.reindex([t_exit]).iloc[0]
                if not np.isfinite(row.yb):
                    continue
                sell = row.yb if side > 0 else 1 - row.ya
            out.append(dict(ticker=ticker, event=r.event, side=side, buy=buy, sell=sell, how=how,
                            hold=t_exit - t_in, pnl=sell - buy - 2 * FEE))
            busy = t_exit
    return pd.DataFrame(out)


def main():
    pd.set_option("display.width", 240)
    OUT.mkdir(parents=True, exist_ok=True)
    L, T = regime(sw.panel("laptop")), regime(sw.panel("pi"))
    bk_L, tk_L = r2.books("laptop", L.ticker.unique()), r2.ticks("laptop", L.ticker.unique())
    bk_T, tk_T = r2.books("pi", T.ticker.unique()), r2.ticks("pi", T.ticker.unique())
    print(f"regime rows: laptop {len(L):,} ({L.ticker.nunique()} contracts), pi {len(T):,} ({T.ticker.nunique()} contracts)")

    grid, picks = [], {}
    for level in ("family", "pool"):
        for grp in sorted(L[level].unique()):
            d = L[L[level] == grp]
            best = None
            corr = []
            for h in HS:
                p = oof(d, h)
                ok = np.isfinite(p) & d[f"y{h}"].notna().values
                if ok.sum() < 500:
                    continue
                corr.append(f"{h}s {np.corrcoef(p[ok], d[f'y{h}'].values[ok])[0,1]:+.2f}")
                for thr in THRS:
                    for entry in ("taker", "maker"):
                        for ex in ("bid", "rest"):
                            x = simulate(d, p, thr, h, entry, ex, bk_L, tk_L)
                            n = len(x)
                            tot = x.pnl.sum() if n else 0.0
                            grid.append(dict(level=level, group=grp, h=h, thr=thr, entry=entry, exit=ex, trades=n,
                                             pnl=x.pnl.mean() if n else np.nan,
                                             gross=(x.sell - x.buy).mean() if n else np.nan, total=tot))
                            if n >= 25 and (best is None or tot > best["total"]):
                                best = dict(h=h, thr=thr, entry=entry, exit=ex, total=tot, trades=n, pnl=tot / n)
            picks[(level, grp)] = best
            print(f"  {level:6s} {grp:8s} out-of-fold corr: {', '.join(corr) or 'too little data'}  "
                  f"({d.ticker.nunique()} contracts)")
    G = pd.DataFrame(grid)
    G.to_csv(OUT / "oof_grid.csv", index=False)

    print("\n=== chosen on laptop out-of-fold -> refit on the whole laptop night -> TEST on Pi ===")
    res, allx = [], {"family": [], "pool": []}
    for (level, grp), b in picks.items():
        if b is None or b["total"] <= 0:
            res.append(dict(level=level, group=grp, chosen="no trading (no positive setting out of fold)"))
            continue
        d, dt = L[L[level] == grp], T[T[level] == grp]
        m = fit(d, b["h"])
        x = simulate(dt, m.predict(dt[sw.FEATS]), b["thr"], b["h"], b["entry"], b["exit"], bk_T, tk_T)
        allx[level].append(x)
        lo, hi = mm.event_ci(x, "pnl") if len(x) > 1 else (np.nan, np.nan)
        res.append(dict(level=level, group=grp,
                        chosen=f"H={b['h']}s thr={b['thr']:.2f} {b['entry']} in / {b['exit']} out",
                        oof_trades=b["trades"], oof_pnl=round(b["pnl"], 4), test_trades=len(x),
                        test_pnl=x.pnl.mean() if len(x) else np.nan, ci_lo=lo, ci_hi=hi,
                        test_gross=(x.sell - x.buy).mean() if len(x) else np.nan,
                        test_total=x.pnl.sum() if len(x) else 0.0))
    print(pd.DataFrame(res).round(4).to_string(index=False))
    for level, xs in allx.items():
        if xs:
            x = pd.concat(xs)
            lo, hi = mm.event_ci(x, "pnl")
            print(f"\n  {level} models combined on TEST: {len(x)} round trips, P&L/trade {x.pnl.mean():+.4f} "
                  f"[{lo:+.4f}, {hi:+.4f}], gross {(x.sell - x.buy).mean():+.4f}, total {x.pnl.sum():+.2f}")

    print("\n  cost check on laptop out of fold (thr 0, H 10 s): average gross capture vs fees by execution")
    c = G[(G.thr == 0) & (G.h == 10)].groupby(["entry", "exit"])[["trades", "gross", "pnl"]].mean()
    print(c.round(4).to_string())


if __name__ == "__main__":
    main()
