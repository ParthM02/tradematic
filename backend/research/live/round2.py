"""Round 2 on recorded ticks: (A) maker entries with queue-position fills, (B) stop-loss /
take-profit exits, (C) a direct up/down settlement model.

Same split as micro_model.py: train on the laptop night (2026-11-17), test on the Pi night
(2026-11-18 00-07 UTC). Fee: $0.02 per contract on every buy and every sell. No added
latency: decisions use the latest data received at second t, and taker orders fill at
the visible ask/bid at t.

(A) Queue-position maker fills. A resting YES bid at price b joins the back of the visible
queue (yes_bid_sz at b). It fills when sellers have traded more than that queue at b
(event-tick side "no" at yes_price b consumes YES bids at b), or when any seller trades
below b (they went through our level). Cancellations ahead of us are ignored, so fills
come later than in reality: conservative on fill rate. NO bids are symmetric. Orders
are cancelled after `ttl` seconds unfilled. One contract, held to settlement.

(B) Exits on the taker entries from micro_model's 120 s signal: sell at the bid, paying
another $0.02, when the bid falls `stop` below the entry price (stop-loss) or rises
`take` above it (take-profit); otherwise hold to settlement.

(C) Settlement model: P(YES) for 15-minute and hourly contracts, sampled every 10 s.
LightGBM boosting on top of the market's own log-odds (init_score), so the model only
learns corrections to the price. Mirror-augmented (YES<->NO) so it cannot learn the
training night's drift. Compared with the market mid on Brier score and accuracy, and
traded when P - ask - fee exceeds a margin chosen on validation.
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import micro_model as mm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FEE = mm.FEE


def books(src, tickers):
    """Per-contract 1 s as-of books: yes_bid, yes_ask, sizes at the best levels."""
    q = pd.read_parquet(mm.SOURCES[src] / "wb_quote.parquet",
                        columns=["symbol", "recv", "yes_bid", "yes_bid_sz", "no_bid", "no_bid_sz"])
    q = q[q.symbol.isin(tickers) & q.yes_bid.notna() & q.no_bid.notna()]
    out = {}
    for tk, g in q.groupby("symbol"):
        s = g.sort_values("recv").groupby(g.recv // 1000).last()
        s = s.reindex(np.arange(s.index.min(), s.index.max() + 1)).ffill()
        out[tk] = pd.DataFrame({"yb": s.yes_bid, "ybs": s.yes_bid_sz, "ya": 1 - s.no_bid, "nbs": s.no_bid_sz})
    return out


def ticks(src, tickers):
    t = pd.read_parquet(mm.SOURCES[src] / "wb_tick.parquet",
                        columns=["symbol", "recv", "yes_price", "volume", "side", "trade_id"])
    t = t[t.symbol.isin(tickers)].drop_duplicates("trade_id")
    t["s"] = t.recv // 1000
    return dict(tuple(t.groupby("symbol")))


# ------------------------------------------------------------------ (A) maker ----
def maker_fill(side, t0, b0, book, tk, ttl):
    """Fill second (or None) for a 1-contract resting bid placed at second t0.

    side +1: YES bid at b0 = current best yes bid; side -1: NO bid at current best no bid,
    expressed in YES price terms as the YES ask a0 (NO bid price = 1 - a0).
    """
    if side > 0:
        queue = book.ybs.get(t0, np.nan)
        win = tk[(tk.s > t0) & (tk.s <= t0 + ttl) & (tk.side == "no")]  # sellers of YES
        through = win[win.yes_price < b0 - 1e-9]
        at = win[np.isclose(win.yes_price, b0)]
    else:
        queue = book.nbs.get(t0, np.nan)
        win = tk[(tk.s > t0) & (tk.s <= t0 + ttl) & (tk.side == "yes")]  # sellers of NO
        through = win[win.yes_price > b0 + 1e-9]
        at = win[np.isclose(win.yes_price, b0)]
    if not np.isfinite(queue):
        return None
    cum = at.volume.cumsum()
    t_q = at.s[cum > queue].min() if (cum > queue).any() else np.inf
    t_t = through.s.min() if len(through) else np.inf
    t = min(t_q, t_t)
    return None if not np.isfinite(t) else int(t)


def maker_eval(d, pred, thr, bk, tk, ttl, gap=60):
    side = np.where(pred > thr, 1, np.where(pred < -thr, -1, 0))
    x = d.assign(side=side, pred=pred)[side != 0].sort_values(["ticker", "t"])
    rows, last = [], {}
    for r in x.itertuples():
        if r.t - last.get(r.ticker, -10**9) < gap or r.ticker not in bk:
            continue
        last[r.ticker] = r.t
        book = bk[r.ticker]
        if r.t not in book.index:
            continue
        b0 = book.yb[r.t] if r.side > 0 else book.ya[r.t]
        f = maker_fill(r.side, r.t, b0, book, tk.get(r.ticker, pd.DataFrame(columns=["s", "side", "yes_price", "volume"])), ttl)
        px = b0 if r.side > 0 else 1 - b0  # price paid for the YES or NO contract
        win = r.y_set if r.side > 0 else 1 - r.y_set
        rows.append(dict(event=r.event, ticker=r.ticker, filled=f is not None, px=px,
                         taker_px=r.ya if r.side > 0 else r.na, win=win,
                         pnl=(win - px - FEE) if f is not None else np.nan,
                         wait=(f - r.t) if f is not None else np.nan))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ (B) exits ----
def exit_eval(trades, bk, stop, take):
    out = []
    for r in trades.itertuples():
        book = bk.get(r.ticker)
        if book is None:
            continue
        path = book.loc[r.t + 1:]
        bid = path.yb if r.side > 0 else 1 - path.ya  # what we could sell our contract for
        win = r.y_set if r.side > 0 else 1 - r.y_set
        hit = bid[(bid <= r.px - stop) | (bid >= r.px + take)] if (stop or take) else bid.iloc[:0]
        if stop is None:
            hit = bid[bid >= r.px + take]
        if take is None:
            hit = bid[bid <= r.px - stop]
        if len(hit):
            out.append(dict(event=r.event, pnl=hit.iloc[0] - r.px - 2 * FEE, exited=True))
        else:
            out.append(dict(event=r.event, pnl=win - r.px - FEE, exited=False))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ (C) settlement ----
CFEATS = mm.FEATS


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def settle_fit(tr):
    t = tr[tr.t % 10 == 0]
    m = t.copy()
    m["mid"] = 1 - m["mid"]
    for c in mm.SIGNED:
        m[c] = -m[c]
    m["y_set"] = 1 - m["y_set"]
    t = pd.concat([t, m], ignore_index=True)
    w = 1.0 / t.groupby("ticker").t.transform("size")  # each contract counts equally
    clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.02, num_leaves=7, min_child_samples=3000,
                             subsample=0.7, subsample_freq=1, colsample_bytree=0.8, reg_lambda=50, verbose=-1)
    clf.fit(t[CFEATS], t.y_set, sample_weight=w, init_score=logit(t.mid))
    return clf


def settle_predict(clf, d):
    raw = clf.predict(d[CFEATS], raw_score=True) + logit(d.mid)
    return 1 / (1 + np.exp(-raw))


def per_contract_scores(d, p):
    d = d.assign(p=p)
    g = d.groupby("ticker")
    w = 1.0 / g.t.transform("size")
    def brier(x):
        return float(np.sum(w * (x - d.y_set) ** 2) / np.sum(w))
    return {"brier_model": brier(d.p), "brier_market": brier(d.mid),
            "acc_model": float(np.sum(w * ((d.p > 0.5) == d.y_set)) / np.sum(w)),
            "acc_market": float(np.sum(w * ((d.mid > 0.5) == d.y_set)) / np.sum(w))}


def settle_trades(d, p, margin, gap=60):
    eY, eN = p - d.ya - FEE, (1 - p) - d.na - FEE
    edge = np.maximum(eY, eN)
    x = d.assign(edge=edge, yes=eY >= eN)[edge > margin].sort_values(["ticker", "t"])
    keep, last = [], {}
    for i, tk, t in zip(x.index, x.ticker, x.t):
        if t - last.get(tk, -10**9) >= gap:
            keep.append(i)
            last[tk] = t
    x = x.loc[keep]
    x["pnl"] = np.where(x.yes, x.y_set - x.ya, (1 - x.y_set) - x.na) - FEE
    x["win"] = np.where(x.yes, x.y_set, 1 - x.y_set)
    return x


def ci(df, col):
    if df.empty or df[col].isna().all():
        return np.nan, np.nan
    return mm.event_ci(df.dropna(subset=[col]), col)


def main():
    pd.set_option("display.width", 220)
    L = pd.read_parquet(mm.OUT / "micro_panel_laptop.parquet")
    T = pd.read_parquet(mm.OUT / "micro_panel_pi.parquet")
    cut = L.t.quantile(0.8)
    tr, va = L[L.t < cut - 120], L[L.t >= cut]
    tr120, va120, te120 = (x.dropna(subset=["y120"]) for x in (tr, va, T))
    model, _ = mm.fit(tr120, "y120")
    pv, pt = model.predict(va120[mm.FEATS]), model.predict(te120[mm.FEATS])
    bk_te = books("pi", te120.ticker.unique())
    tk_te = ticks("pi", te120.ticker.unique())
    bk_va = books("laptop", va120.ticker.unique())
    tk_va = ticks("laptop", va120.ticker.unique())

    print("=== (A) maker entries: rest a bid at the best bid on the predicted side ===")
    res = []
    for thr in (0.0, 0.01, 0.02):
        for ttl in (30, 120):
            for name, d, p, bk, tk in [("valid", va120, pv, bk_va, tk_va), ("test", te120, pt, bk_te, tk_te)]:
                x = maker_eval(d, p, thr, bk, tk, ttl)
                f = x[x.filled]
                lo, hi = ci(f, "pnl")
                res.append(dict(set=name, thr=thr, ttl=ttl, signals=len(x), fill_rate=x.filled.mean(),
                                maker_px=f.px.mean(), taker_px_would_be=f.taker_px.mean(), win=f.win.mean(),
                                pnl_fill=f.pnl.mean(), ci_lo=lo, ci_hi=hi, total=f.pnl.sum(), wait_s=f.wait.median()))
    print(pd.DataFrame(res).round(4).to_string(index=False))
    # no-signal control: same rule, side chosen by coin flip (adverse selection baseline)
    rng = np.random.default_rng(0)
    coin = rng.choice([-1.0, 1.0], len(te120)) * 0.02
    x = maker_eval(te120, coin, 0.01, bk_te, tk_te, 120)
    f = x[x.filled]
    print(f"  control (random side, ttl 120 s, test): fill rate {x.filled.mean():.2f}, "
          f"P&L/fill {f.pnl.mean():+.4f}, win {f.win.mean():.3f} at avg price {f.px.mean():.3f}")

    print("\n=== (B) exits on taker entries (validation-chosen 120 s signal, threshold 0.02) ===")
    taker = mm.trades(te120, pt, 0.02)
    rows = []
    for stop, take in [(None, None), (0.05, None), (0.10, None), (0.20, None), (None, 0.05), (None, 0.10),
                       (0.10, 0.10), (0.05, 0.15)]:
        if stop is None and take is None:
            e = pd.DataFrame({"event": taker.event, "pnl": taker.pnl_set, "exited": False})
        else:
            e = exit_eval(taker, bk_te, stop if stop is not None else 9, take if take is not None else 9)
        lo, hi = ci(e, "pnl")
        rows.append(dict(stop=stop, take=take, trades=len(e), exited=e.exited.mean(), pnl=e.pnl.mean(),
                         ci_lo=lo, ci_hi=hi, sd=e.pnl.std()))
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    print("\n=== (C) up/down settlement model (boosted on the market's own odds) ===")
    clf = settle_fit(tr)
    for name, d in [("valid", va), ("test", T)]:
        p = settle_predict(clf, d)
        s = per_contract_scores(d, p)
        print(f"  {name}: {d.ticker.nunique()} contracts / {d.event.nunique()} events | Brier model "
              f"{s['brier_model']:.4f} vs market {s['brier_market']:.4f} | accuracy model {s['acc_model']:.3f} "
              f"vs market {s['acc_market']:.3f}")
        for nm, sub in [("15m", d.is15 == 1), ("hourly", d.is15 == 0)]:
            ss = per_contract_scores(d[sub], p[sub.values])
            print(f"     {nm}: Brier {ss['brier_model']:.4f} vs {ss['brier_market']:.4f}, "
                  f"accuracy {ss['acc_model']:.3f} vs {ss['acc_market']:.3f}")
    rows = []
    pva, pte = settle_predict(clf, va), settle_predict(clf, T)
    for margin in (0.0, 0.01, 0.02, 0.04):
        for name, d, p in [("valid", va, pva), ("test", T, pte)]:
            x = settle_trades(d, p, margin)
            lo, hi = ci(x, "pnl")
            rows.append(dict(set=name, margin=margin, trades=len(x), events=x.event.nunique() if len(x) else 0,
                             win=x.win.mean() if len(x) else np.nan, pred_edge=x.edge.mean() if len(x) else np.nan,
                             pnl=x.pnl.mean() if len(x) else np.nan, ci_lo=lo, ci_hi=hi))
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
