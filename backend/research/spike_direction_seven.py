"""Search directional features on the first seven sessions only."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend.research import spike_action_value as bot
from backend.research.strike_pairs import load_books

GROUPS = {
    "midpoint calibration": [],
    "strike history": ["time_above", "recrosses", "distance_vol"],
    "spot momentum": ["move5", "move30", "move120"],
    "contract response": ["response2", "response10", "depth"],
    "spike geometry": [
        "log_seconds_left",
        "log_clearance",
        "settlement_margin_in_volatility",
        "spike_in_volatility",
        "prior_trend_in_volatility",
    ],
}


def features(cap):
    path = bot.ART / ("strike_day_seven_20261125" if cap == 25 else "strike_online_20261124/input")
    panel = (
        pd.read_parquet(path / f"capture_{cap}.parquet")
        .sort_values("decision_ms")
        .drop_duplicates("ticker")
    )
    root = (
        bot.ART.parents[1]
        / "data"
        / f"pi_kaggle_refresh_202611{cap}"
        / ("parquet_shock" if cap <= 20 else "parquet")
    )
    ticks = pd.read_parquet(root / "cb_ticker.parquet")
    ticks = ticks.loc[
        ticks.recv.ge(ticks.ts) & ticks.bid.gt(0) & ticks.ask.ge(ticks.bid)
    ].sort_values(["recv", "ts"], kind="stable")
    ticks = ticks.loc[ticks.ts.ge(ticks.groupby("product").ts.cummax())]
    books = dict(tuple(load_books([root], panel.ticker).groupby("ticker")))
    rows = []
    for asset, group in panel.groupby("asset"):
        tape = ticks.loc[ticks["product"].eq(asset + "-USD")]
        times = tape.recv.to_numpy()
        prices = 10000 * np.log((tape.bid + tape.ask).to_numpy() / 2)
        for r in group.itertuples():
            sign = 1 if r.side == "yes" else -1
            grid = np.arange(r.decision_ms - 120000, r.decision_ms + 1, 1000)
            ix = times.searchsorted(grid, side="right") - 1
            px = np.where(
                (ix >= 0) & (grid - tape.ts.to_numpy()[ix] <= 2000), sign * prices[ix], np.nan
            )
            delta = px[-1] - px
            # Gap to strike at each sample equals current signed clearance minus subsequent move.
            gap = r.overshoot_bps - delta[-31:]
            valid = np.isfinite(gap)
            pairs = valid[1:] & valid[:-1]
            increments = np.diff(px[-31:])[pairs]
            sd = increments.std() if len(increments) >= 20 else np.nan
            book = books[r.ticker]
            clocks = r.decision_ms - np.array([1, 2001, 10001])
            j = book.recv.to_numpy().searchsorted(clocks, side="right") - 1
            yes_mid = (book.yes.to_numpy()[j] + 1 - book.no.to_numpy()[j]) / 2
            yes_mid[(j < 0) | (clocks - book.ts.to_numpy()[j] > 3000)] = np.nan
            q = book.iloc[j[0]]
            depth = (
                sign * (q.yes_bid_sz - q.no_bid_sz) / max(1, q.yes_bid_sz + q.no_bid_sz)
                if np.isfinite(yes_mid[0])
                else np.nan
            )
            rows.append(
                dict(
                    ticker=r.ticker,
                    time_above=(gap[valid] > 0).mean() if valid.sum() >= 20 else np.nan,
                    recrosses=((gap[1:] > 0) != (gap[:-1] > 0))[pairs].mean()
                    if pairs.sum() >= 20
                    else np.nan,
                    distance_vol=r.overshoot_bps / max(sd, 0.1) if np.isfinite(sd) else np.nan,
                    move5=delta[-6],
                    move30=delta[-31],
                    move120=delta[0],
                    response2=sign * (yes_mid[0] - yes_mid[1]),
                    response10=sign * (yes_mid[0] - yes_mid[2]),
                    depth=depth,
                )
            )
    return panel.merge(pd.DataFrame(rows), on="ticker", validate="one_to_one")


def main():
    data = pd.concat([features(n) for n in [19, 20, 22, 24, 25]], ignore_index=True)
    data = data.loc[data.decision_ms.ge(bot.START - 2 * bot.DAY)].copy()
    data["day"] = (data.decision_ms - bot.START) // bot.DAY
    assert not data.ticker.duplicated().any() and set(data.day) == set(range(-2, 5))
    forecasts = []
    singles = {col: [col] for col in GROUPS["strike history"]}
    for day in range(5):
        train = data.loc[
            data.day.lt(day)
            & data.settlement_recv_ms.lt(bot.START + day * bot.DAY)
            & data.won.notna()
        ]
        test = data.loc[data.day.eq(day) & data.won.notna()].copy()
        test["market"] = test.book_same_side
        for name, extra in (GROUPS | singles).items():
            cols = ["market_logit", *extra]
            model = make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1)
            )
            model.fit(train[cols], train.won)
            test[name] = model.predict_proba(test[cols])[:, 1]
        forecasts.append(test)
    all_rows = pd.concat(forecasts)

    def report(g):
        for name in ["market", *GROUPS, *singles]:
            p = g[name]
            correct = p.ge(0.5).eq(g.won.eq(1))
            print(
                name,
                len(p),
                round(((p - g.won) ** 2).mean(), 5),
                round(correct.mean(), 4),
                int(correct.sum()),
            )

    dev = all_rows.loc[all_rows.day.lt(3) & all_rows.settlement_recv_ms.lt(bot.START + 3 * bot.DAY)]
    best = min((n for n in GROUPS if GROUPS[n]), key=lambda n: ((dev[n] - dev.won) ** 2).mean())
    print("selection Nov 20–22")
    report(dev)
    print("confirmation Nov 23–24")
    g = all_rows.loc[all_rows.day.ge(3)]
    report(g)
    for day, part in g.groupby("day"):
        for n in ["market", best]:
            print(
                day,
                n,
                pd.crosstab(part.won, part[n].ge(0.5)).to_numpy().tolist(),
                round(((part[n] - part.won) ** 2).mean(), 5),
            )
    print("chosen", best, "session counts", data.groupby("day").size().to_dict())
    dest = bot.ART / "spike_direction_seven"
    dest.mkdir(exist_ok=True)
    all_rows.to_parquet(dest / "forecasts.parquet", index=False)


if __name__ == "__main__":
    main()
