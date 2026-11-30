"""Walk-forward evaluation of Coinbase price-path filters on spike-action entries."""

import numpy as np
import pandas as pd

from backend.research import spike_action_value as bot

PATH_FEATURES = ["last_move", "efficiency", "recent_range_position", "prior_chop", "quote_rate"]


def spot_features(panel, capture):
    source = (
        bot.ART.parents[1] / "data" / f"pi_kaggle_refresh_202611{capture}/parquet/cb_ticker.parquet"
    )
    ticks = pd.read_parquet(source)
    ticks = ticks.loc[ticks.recv.ge(ticks.ts) & ticks.bid.gt(0) & ticks.ask.ge(ticks.bid)]
    ticks = ticks.sort_values(["recv", "ts"], kind="stable")
    ticks = ticks.loc[ticks.ts.ge(ticks.groupby("product").ts.cummax())]
    result = []
    for asset, group in panel.groupby("asset"):
        tape = ticks.loc[ticks["product"].eq(asset + "-USD")]
        clock = tape.recv.to_numpy()
        mid = np.log((tape.bid + tape.ask).to_numpy() / 2)
        for row in group.itertuples():
            grid = np.arange(row.decision_ms - 30000, row.decision_ms + 1, 100)
            idx = np.searchsorted(clock, grid, side="right") - 1
            values = np.full(5, np.nan)
            if idx[-21] >= 0 and (grid[-21:] - clock[idx[-21:]]).max() <= 3000:
                sign = 1 if row.side == "yes" else -1
                path = sign * mid[idx] * 10000
                recent = path[-21:]
                prior = path[:-20]
                # Flat windows have zero efficiency and a neutral range position.
                values = [
                    path[-1] - path[-4],
                    (recent[-1] - recent[0]) / max(np.abs(np.diff(recent)).sum(), 0.001),
                    2 * (recent[-1] - recent.mean()) / max(np.ptp(recent), 0.001),
                    (np.abs(np.diff(prior)).sum() - abs(prior[-1] - prior[0]))
                    if idx.min() >= 0 and (grid - clock[idx]).max() <= 3000
                    else np.nan,
                    (idx[-1] - idx[-21]) / 2,
                ]
            if idx[-21] >= 0:
                values[-1] = (idx[-1] - idx[-21]) / 2
            result.append([row.ticker, row.decision_ms, *values])
    return panel.merge(
        pd.DataFrame(result, columns=["ticker", "decision_ms", *PATH_FEATURES]),
        validate="one_to_one",
    )


def metrics(frame):
    scored = frame.loc[frame.hybrid_fill & frame.won.notna()]
    wins = scored.follow.eq(scored.won.eq(1)).sum()
    return int(wins), len(scored), wins / len(scored), scored.hybrid.sum()


def main():
    batches = []
    for cap in (22, 24, 25):
        directory = bot.ART / (
            "strike_day_seven_20261125" if cap == 25 else "strike_online_20261124/input"
        )
        batches.append(spot_features(pd.read_parquet(directory / f"capture_{cap}.parquet"), cap))
    data = bot.actions(pd.concat(batches, ignore_index=True))
    data["day"] = (data.decision_ms - bot.START) // bot.DAY
    for feature in PATH_FEATURES[:3]:
        data[feature] *= np.where(data.follow, 1, -1)

    def replay(day, end):
        train = data.loc[
            data.day.lt(day)
            & data.settlement_recv_ms.lt(bot.START + day * bot.DAY)
            & data.hybrid.notna()
        ]
        model = bot.fit_models(train, 100)
        return bot.select(bot.score(model, data.loc[data.day.between(day, end)]), 0.01)

    validation = pd.concat([replay(day, day) for day in (1, 2)])

    # Each fold's numeric threshold uses only crossings from earlier sessions.
    def filter_rows(rows, feature, above, split):
        history = data.loc[data.day.lt(split)]
        # Calibrate separately by action so a directional filter does not just select follows.
        threshold = rows.follow.map(history.groupby("follow")[feature].median())
        return rows.loc[rows[feature].ge(threshold) if above else rows[feature].lt(threshold)]

    options = []
    for feature in PATH_FEATURES:
        for above in (True, False):
            lifts = []
            for day, group in validation.groupby("day"):
                known = group.loc[group.settlement_recv_ms.lt(bot.START + 3 * bot.DAY)]
                kept = filter_rows(known, feature, above, day)
                lifts.append(metrics(kept)[2] - metrics(known)[2])
            options.append((min(lifts), np.mean(lifts), feature, above))
    worst, average, feature, above = max(options)
    print("validation choice (worst lift, average lift, feature, above median)", max(options))
    test = replay(3, 4)
    reference = pd.read_parquet(bot.ART / "spike_action_value/test_orders.parquet")
    assert set(zip(test.ticker, test.yes)) == set(zip(reference.ticker, reference.yes))
    filtered = filter_rows(test, feature, above, 3)
    print("thresholds", data.loc[data.day.lt(3)].groupby("follow")[feature].median().to_dict())
    print("eligible", metrics(test.loc[test[feature].notna()]))
    print("missing", test[feature].isna().sum())
    for name, batch in [("baseline", test), ("filtered", filtered)]:
        for day, group in batch.groupby("day"):
            print(name, day, metrics(group))
        print(
            name,
            "combined",
            metrics(batch),
            "attempts",
            len(batch),
            "print pnl",
            batch["print"].sum(),
        )
        for follow, group in batch.groupby("follow"):
            print(name, "follow", follow, metrics(group))
    print("validation candidates", sorted(options, reverse=True))


if __name__ == "__main__":
    main()
