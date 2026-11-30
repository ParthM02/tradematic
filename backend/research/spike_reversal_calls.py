"""Selective reversal forecasts at a strike crossing and after two seconds of tape."""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend.research import spike_action_value as bot
from backend.research.spike_direction_seven import GROUPS, features
from backend.research.strike_pairs import load_books

BASE = ["market_logit", *dict.fromkeys(c for group in GROUPS.values() for c in group), "eth", "sol"]
DELAY = ["margin2", "retreat", "fraction_back", "late_mid", "mid_change"]


def observations(cap):
    panel = features(cap)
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
    derived = []
    for asset, part in panel.groupby("asset"):
        t = ticks.loc[ticks["product"].eq(asset + "-USD")]
        clock = t.recv.to_numpy()
        midpoint = (t.bid + t.ask).to_numpy() / 2
        for r in part.itertuples():
            grid = r.decision_ms + np.arange(0, 2001, 100)
            ix = clock.searchsorted(grid, side="right") - 1
            ix[0] = clock.searchsorted(grid[0], side="left") - 1
            sign = 1 if r.side == "yes" else -1
            path = r.overshoot_bps + sign * 10000 * np.log(midpoint[ix] / midpoint[ix[0]])
            path[(ix < 0) | (grid - t.ts.to_numpy()[ix] > 1000)] = np.nan
            b = books[r.ticker]
            j = b.recv.searchsorted(grid[-1], side="right") - 1
            q = b.iloc[j]
            mid = (q.yes + 1 - q.no) / 2
            if sign < 0:
                mid = 1 - mid
            if j < 0 or grid[-1] - q.ts > 3000:
                mid = np.nan
            valid = path[np.isfinite(path)]
            derived.append(
                (
                    r.ticker,
                    path[-1],
                    path[-1] - valid.max() if len(valid) else np.nan,
                    (valid < 0).mean() if len(valid) else np.nan,
                    mid,
                    mid - r.book_same_side,
                )
            )
    return panel.merge(pd.DataFrame(derived, columns=["ticker", *DELAY]), validate="one_to_one")


def model(kind):
    if kind == "trees":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(
                n_estimators=160, min_samples_leaf=15, max_features=0.8, random_state=17, n_jobs=2
            ),
        )
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.08)
    )


def main():
    data = pd.concat([observations(n) for n in (19, 20, 22, 24, 25)], ignore_index=True)
    data["day"] = (data.decision_ms - bot.START) // bot.DAY
    data = data.loc[data.day.between(-2, 4)].copy()
    assert not data.ticker.duplicated().any()
    dest = bot.ART / "spike_reversal_calls"
    dest.mkdir(exist_ok=True)
    for delayed in (False, True):
        panel = (
            data.loc[
                data.margin2.notna()
                & data.late_mid.notna()
                & (data.decision_ms + 2000 < data.close_ms)
            ]
            if delayed
            else data
        )
        mid = "late_mid" if delayed else "book_same_side"
        cols = BASE + DELAY if delayed else BASE

        def predict(train, test, kind):
            fields = [mid] if kind == "mid" else cols
            fit = model(kind).fit(train[fields], 1 - train.won)
            return fit, fit.predict_proba(test[fields])[:, 1]

        validation = []
        for day in range(3):
            train = panel.loc[
                panel.day.lt(day)
                & panel.settlement_recv_ms.lt(bot.START + day * bot.DAY)
                & panel.won.notna()
            ]
            val = panel.loc[
                panel.day.eq(day)
                & panel.settlement_recv_ms.lt(bot.START + 3 * bot.DAY)
                & panel.won.notna()
            ].copy()
            for k in ("mid", "linear", "trees"):
                _, val[k] = predict(train, val, k)
            validation.append(val)
        val = pd.concat(validation)

        def choose(kinds):
            options = []
            for k in kinds:
                for quantile in (0.5, 0.65, 0.8):
                    cut = val[k].quantile(quantile)
                    calls = val.loc[val[k].ge(cut)]
                    tp = (calls.won == 0).sum()
                    fhalf = 1.25 * tp / (len(calls) + 0.25 * (val.won == 0).sum())
                    options.append((fhalf, k, cut))
            return max(options)

        train = panel.loc[
            panel.day.lt(3)
            & panel.settlement_recv_ms.lt(bot.START + 3 * bot.DAY)
            & panel.won.notna()
        ]
        test = panel.loc[panel.day.ge(3) & panel.won.notna()].copy()
        for label, kinds in [("benchmark", ["mid"]), ("candidate", ["linear", "trees"])]:
            _, k, cut = choose(kinds)
            fit, test["probability"] = predict(train, test, k)
            test["call"] = test.probability.ge(cut)
            if label == "candidate":
                joblib.dump(
                    dict(model=fit, features=cols, threshold=cut, delay_ms=2000 * int(delayed)),
                    dest / f"policy_{int(delayed)}.joblib",
                )
            test.to_parquet(dest / f"{label}_{int(delayed)}.parquet", index=False)
            for day, g in [("all", test), *test.groupby("day")]:
                a = g.loc[g.call]
                print(
                    delayed,
                    label,
                    k,
                    round(cut, 3),
                    day,
                    len(g),
                    len(a),
                    int(a.won.eq(0).sum()),
                    int(g.won.eq(0).sum()),
                    round(((g.probability - (1 - g.won)) ** 2).mean(), 4),
                )
            if label == "candidate":
                n = int(test.call.sum())
                print("same-count market ranking wins", test.nsmallest(n, mid).won.eq(0).sum(), n)
                if not delayed:
                    fills = bot.actions(test.loc[test.call])
                    fade = fills.loc[~fills.follow]
                    print(
                        "reversal P&L",
                        fade[["hybrid", "print"]].sum().to_dict(),
                        "fills",
                        fade.hybrid_fill.sum(),
                        fade.print_fill.sum(),
                    )


if __name__ == "__main__":
    main()
