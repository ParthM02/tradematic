"""Day-blocked tests of incremental features at the first strike crossing."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit, ndtr

from backend.research import spike_action_value as bot

SETS = {
    "calibration": [],
    "diffusion": ["fair_gap"],
    "impulse": ["shock", "trend", "alignment"],
    "noise": ["resolution", "spread", "shock_x_resolution"],
    "combined": [
        "fair_gap",
        "shock",
        "trend",
        "alignment",
        "resolution",
        "spread",
        "shock_x_resolution",
    ],
}


def load():
    parts = []
    for cap in (19, 20, 22, 24, 25, 27):
        directory = {25: "strike_day_seven_20261125", 27: "spike_depth_holdout_20261127"}.get(
            cap, "strike_online_20261124/input"
        )
        parts.append(pd.read_parquet(bot.ART / directory / f"capture_{cap}.parquet"))
    d = pd.concat(parts, ignore_index=True).sort_values("decision_ms").drop_duplicates("ticker")
    d["day"] = (d.decision_ms - bot.START) // bot.DAY
    d = d.loc[d.day.between(-2, 6)].copy()
    d["market"] = d.book_same_side.clip(0.005, 0.995)
    d["zmarket"] = logit(d.market)
    # Gaussian continuation probability using projected settlement margin in local volatility units.
    margin = d.settlement_margin_in_volatility.clip(-4, 4)
    d["fair_gap"] = ndtr(margin) - d.market
    d["resolution"] = margin.abs()
    d["shock"] = d.spike_in_volatility.clip(-10, 10)
    d["trend"] = d.prior_trend_in_volatility.clip(-10, 10)
    d["alignment"] = d.shock * d.trend
    d["spread"] = d.yes_ask + d.no_ask - 1
    d["shock_x_resolution"] = d.shock * d.resolution
    return d


def predict(train, test, cols):
    cols = ["zmarket", *cols]
    median = train[cols].median().fillna(0)
    a = train[cols].fillna(median)
    scale = a.std().replace(0, 1).fillna(1)

    def design(frame):
        return np.column_stack(
            [np.ones(len(frame)), ((frame[cols].fillna(median) - a.mean()) / scale).clip(-4, 4)]
        )

    x = design(train)
    y = train.won.to_numpy()
    offset = train.zmarket.to_numpy()
    # Give each historical session equal total weight; shrink corrections toward zero.
    w = 1 / train.groupby("day").day.transform("size").to_numpy()
    w = w / w.sum()

    def loss(beta):
        z = offset + x @ beta
        return w @ (np.logaddexp(0, z) - y * z) + 0.05 * (beta @ beta), x.T @ (
            w * (expit(z) - y)
        ) + 0.1 * beta

    fit = minimize(loss, np.zeros(x.shape[1]), jac=True, method="BFGS")
    assert fit.success, fit.message
    return expit(test.zmarket.to_numpy() + design(test) @ fit.x)


def report(d, name, baseline):
    delta = (d[baseline] - d.won) ** 2 - (d[name] - d.won) ** 2
    daily = delta.groupby(d.day).mean()
    print(
        name,
        "paired Brier gains",
        daily.round(5).tolist(),
        "mean",
        round(daily.mean(), 5),
        "worst leave-one-out",
        round(((daily.sum() - daily) / (len(daily) - 1)).min(), 5),
    )
    return daily


def trade(g, name):
    actions = bot.actions(g)
    actions["edge"] = (
        np.where(actions.follow, actions[name], 1 - actions[name]) - actions.limit - bot.FEE
    )
    selected = (
        actions.loc[actions.edge.ge(0.02)]
        .sort_values("edge", ascending=False)
        .drop_duplicates("ticker")
    )
    return (
        len(selected),
        int(selected.hybrid_fill.sum()),
        round(selected.hybrid.sum(), 3),
        round(selected["print"].sum(), 3),
    )


def main():
    d = load()
    rows = []
    for day in range(7):
        split = min(day, 5)  # freeze the seven-session fit for both final days
        train = d.loc[
            d.day.lt(split) & d.settlement_recv_ms.lt(bot.START + split * bot.DAY) & d.won.notna()
        ]
        test = d.loc[d.day.eq(day) & d.won.notna()].copy()
        assert set(train.ticker).isdisjoint(test.ticker)
        for name, cols in SETS.items():
            test[name] = predict(train, test, cols)
        rows.append(test)
    out = pd.concat(rows)
    dev = out.loc[out.day.lt(5) & out.settlement_recv_ms.lt(bot.START + 5 * bot.DAY)]
    final = out.loc[out.day.ge(5)]
    candidates = []
    for name in list(SETS)[1:]:
        daily = report(dev, name, "calibration")
        worst = ((daily.sum() - daily) / (len(daily) - 1)).min()
        if (daily > 0).sum() >= 4 and worst > 0:
            candidates.append((worst, name))
    nominee = max(candidates)[1] if candidates else "calibration"
    print(
        "NOMINEE",
        nominee,
        "counts",
        dev.groupby("day").size().tolist(),
        final.groupby("day").size().tolist(),
    )
    for name in SETS:
        if name != "calibration":
            report(final, name, "calibration")
    for name in dict.fromkeys(["market", "calibration", nominee]):
        print(
            "FINAL",
            name,
            round(((final[name] - final.won) ** 2).mean(), 5),
            int(final[name].ge(0.5).eq(final.won.eq(1)).sum()),
            trade(final, name),
        )
    dest = bot.ART / "spike_robustness"
    dest.mkdir(exist_ok=True)
    out.to_parquet(dest / "forecasts.parquet", index=False)


if __name__ == "__main__":
    main()
