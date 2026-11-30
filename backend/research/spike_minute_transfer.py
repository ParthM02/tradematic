"""Train on minute-close strike crossings, then freeze and replay recorder crossings."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from scipy.special import logit

from backend.research import spike_action_value as bot
from backend.research.settlement_replay import ASSETS, market_windows, utc_ms

MIN = 60000
ROOT = bot.ART.parents[1] / "data"
EXTRA = ["clearance", "trend"]


def context(bars):
    bars = bars.sort_index()
    bars = bars.reindex(range(int(bars.index.min()), int(bars.index.max()) + MIN, MIN))
    lp = np.log(bars)
    return pd.DataFrame(
        dict(
            vol=lp.diff().rolling(60, min_periods=45).std() * 10000,
            trend=lp.diff(5) * 10000,
            price=bars,
        )
    )


def attach(rows, bars, prior):
    b = bars.reindex(prior)
    vol = b.vol.to_numpy().clip(0.1)
    rows["clearance"] = (
        rows.overshoot_bps / (vol * np.sqrt((rows.seconds_left / 60).clip(lower=1 / 3)))
    ).clip(-5, 5)
    rows["trend"] = (rows.sign * b.trend.to_numpy() / (vol * np.sqrt(5))).clip(-5, 5)
    rows["book"] = logit(rows.book_same_side.clip(0.005, 0.995))
    return rows.dropna(subset=["book", *EXTRA, "won"])


def history():
    parts = []
    for directory in [
        ROOT,
        ROOT / "fresh_20260815_20260912",
        ROOT / "fifteen_minute_holdout_nov09_16",
    ]:
        for asset in ASSETS:
            path = directory / "kalshi" / f"markets_{asset}USD.csv"
            if not path.exists():
                continue
            m = market_windows(
                pd.read_csv(
                    path, usecols=["ticker", "open_time", "close_time", "floor_strike", "result"]
                )
            )
            m = m.loc[m.floor_strike.gt(0) & m.result.isin(["yes", "no"])]
            q = pd.read_csv(
                directory / "kalshi" / f"candles_{asset}USD.csv",
                usecols=["ticker", "end_ts", "yes_bid", "yes_ask"],
            )
            q = q.merge(m, on="ticker", validate="many_to_one")
            q["decision_ms"] = q.end_ts * 1000
            q["seconds_left"] = (q.close_ms - q.decision_ms) / 1000
            q = q.loc[
                q.seconds_left.between(60, 600)
                & q.yes_bid.gt(0)
                & q.yes_ask.lt(1)
                & q.yes_ask.ge(q.yes_bid)
            ].copy()
            spot = pd.read_csv(
                directory / "coinbase" / f"{asset.lower()}usd_m1_bars_coinbase.csv",
                usecols=["dt", "close"],
            )
            bars = context(
                pd.Series(spot.close.to_numpy(), index=utc_ms(spot.dt) + MIN)
                .groupby(level=0)
                .last()
            )
            now = bars.price.reindex(q.decision_ms).to_numpy()
            prior = bars.price.reindex(q.decision_ms - MIN).to_numpy()
            q["sign"] = np.sign(now - prior)
            q["overshoot_bps"] = 10000 * q.sign * np.log(now / q.floor_strike)
            q = (
                q.loc[
                    q.overshoot_bps.ge(0)
                    & (q.sign * (prior - q.floor_strike) < 0)
                    & (10000 * abs(np.log(now / prior)) >= 2)
                ]
                .sort_values("decision_ms")
                .drop_duplicates("ticker")
                .copy()
            )
            mid = (q.yes_ask + q.yes_bid) / 2
            q["book_same_side"] = np.where(q.sign > 0, mid, 1 - mid)
            q["won"] = q.sign.gt(0).eq(q.result.eq("yes")).astype(float)
            parts.append(attach(q, bars, q.decision_ms - MIN))
    return pd.concat(parts, ignore_index=True).drop_duplicates("ticker")


def recorded():
    parts = []
    for cap in (19, 20, 22, 24, 25, 27):
        directory = {25: "strike_day_seven_20261125", 27: "spike_depth_holdout_20261127"}.get(
            cap, "strike_online_20261124/input"
        )
        panel = (
            pd.read_parquet(bot.ART / directory / f"capture_{cap}.parquet")
            .sort_values("decision_ms")
            .drop_duplicates("ticker")
        )
        ticks = pd.read_parquet(
            ROOT
            / f"pi_kaggle_refresh_202611{cap}"
            / ("parquet_shock" if cap <= 20 else "parquet")
            / "cb_ticker.parquet"
        )
        ticks = ticks.loc[
            ticks.recv.ge(ticks.ts)
            & ticks.bid.gt(0)
            & ticks.ask.ge(ticks.bid)
            & (ticks.recv - ticks.ts).le(2000)
        ].sort_values(["recv", "ts"], kind="stable")
        ticks = ticks.loc[ticks.ts.ge(ticks.groupby("product").ts.cummax())]
        ticks["end"] = (ticks.recv // MIN + 1) * MIN
        ticks["price"] = (ticks.ask + ticks.bid) / 2
        for asset, g in panel.groupby("asset"):
            bars = context(
                ticks.loc[ticks["product"].eq(asset + "-USD")].groupby("end").price.last()
            )
            g = g.assign(sign=np.where(g.side.eq("yes"), 1, -1))
            parts.append(attach(g, bars, (g.decision_ms - 1000) // MIN * MIN))
    return pd.concat(parts, ignore_index=True)


def fit(train, g):
    out = g.copy()
    for name, cols in [("cal", ["book"]), ("aug", ["book", *EXTRA])]:
        m = LogisticRegression(C=0.1).fit(train[cols], train.won)
        out[name] = m.predict_proba(g[cols])[:, 1]
    return out


def metrics(g):
    for n in ["book_same_side", "cal", "aug"]:
        print(
            n,
            round(((g[n] - g.won) ** 2).mean(), 5),
            int(g[n].ge(0.5).eq(g.won.eq(1)).sum()),
            len(g),
        )
    return (g.cal - g.won) ** 2 - (g.aug - g.won) ** 2


def main():
    h = history().sort_values("decision_ms")
    h["week"] = pd.to_datetime(h.decision_ms, unit="ms").dt.to_period("W").dt.start_time
    weeks = sorted(h.week.unique())
    hold = []
    for w in weeks[4:]:
        t = h.loc[h.close_ms.lt(pd.Timestamp(w).value // 1000000)]
        if t.won.nunique() == 2:
            hold.append(fit(t, h.loc[h.week.eq(w)]))
    hist = pd.concat(hold)
    print("historical first/last, train pool", h.week.min(), h.week.max(), len(h))
    gain = metrics(hist).groupby(hist.week).mean()
    print("weeks improved/total", gain.gt(0).sum(), len(gain), "median improvement", gain.median())
    rec = recorded()
    assert rec.ticker.is_unique and h.close_ms.max() < rec.decision_ms.min()
    r = fit(h, rec)
    r["day"] = (r.decision_ms - bot.START) // bot.DAY
    r = r.loc[r.day.between(-2, 6)].copy()
    gain = metrics(r).groupby(r.day).mean()
    print("recorded daily gains", gain.round(5).to_dict())
    for n in ["cal", "aug"]:
        a = bot.actions(r)
        a["edge"] = np.where(a.follow, a[n], 1 - a[n]) - a.limit - bot.FEE
        orders = (
            a.loc[a.edge.ge(0.02)].sort_values("edge", ascending=False).drop_duplicates("ticker")
        )
        print(
            n,
            orders.groupby("day")[["hybrid", "print"]].sum().round(3).to_dict(),
            orders.hybrid.sum(),
            orders["print"].sum(),
            orders.hybrid_fill.sum(),
            orders.print_fill.sum(),
        )
    dest = bot.ART / "spike_minute_transfer"
    dest.mkdir(exist_ok=True)
    hist.to_parquet(dest / "historical_forecasts.parquet", index=False)
    r.to_parquet(dest / "recorded_forecasts.parquet", index=False)


if __name__ == "__main__":
    main()
