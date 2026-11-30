"""Fit a one-contract continuation/reversal policy and replay the Nov 23–24 sessions."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend.research.settlement_replay import FEE

ART = Path(__file__).resolve().parent / "artifacts"
START = pd.Timestamp("2026-11-20T07:00Z").value // 1_000_000
DAY = 86_400_000
FEATURES = [
    "side_mid",
    "spread",
    "limit",
    "log_seconds_left",
    "log_clearance",
    "spike_in_volatility",
    "prior_trend_in_volatility",
    "settlement_margin_in_volatility",
    "eth",
    "sol",
]


def actions(panel, *, historical=True):
    """Produce both possible actions and their historical execution evidence."""
    frames = []
    for follow in [True, False]:
        yes = panel.side.eq("yes").eq(follow)
        frame = panel.assign(follow=follow, yes=yes, spread=panel.yes_ask + panel.no_ask - 1)
        frame["side_mid"] = np.where(follow, panel.book_same_side, 1 - panel.book_same_side)
        frame["limit"] = np.where(yes, panel.yes_ask, panel.no_ask)
        if not historical:
            frames.append(frame)
            continue
        win = np.where(follow, panel.won, 1 - panel.won)
        quote = np.where(yes, panel.quote_yes_capacity, panel.quote_no_capacity) >= 1
        tape = np.where(yes, panel.print_yes_capacity, panel.print_no_capacity) >= 1
        price = np.where(yes, panel.quote_yes_price, panel.quote_no_price)
        for mode, fill, cost in [
            ("quote", quote, price),
            ("print", tape, frame.limit),
            ("hybrid", quote | tape, np.where(quote, price, frame.limit)),
        ]:
            frame[mode] = np.where(fill, win - cost - FEE, 0)
            frame[mode + "_fill"] = fill
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def fit_models(train, penalty):
    """Estimate net dollars per submitted order, including unfilled attempts."""
    models = {}
    for follow, group in train.groupby("follow"):
        model = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=penalty)
        )
        model.fit(
            group[FEATURES],
            group.hybrid,
            ridge__sample_weight=1 / group.groupby("ticker").ticker.transform("size"),
        )
        models[follow] = model
    return models


def score(models, future):
    predictions = []
    for follow, model in models.items():
        part = future.loc[future.follow.eq(follow)].copy()
        part["value"] = model.predict(part[FEATURES])
        predictions.append(part)
    return pd.concat(predictions).sort_values(
        ["decision_ms", "ticker", "value"], ascending=[True, True, False]
    )


def select(rows, gate):
    return rows.loc[rows.value.ge(gate)].drop_duplicates("ticker")


def main():
    inputs = ART / "strike_online_20261124/input"
    panel = pd.concat(
        [pd.read_parquet(inputs / f"capture_{i}.parquet") for i in [22, 24]]
        + [pd.read_parquet(ART / "strike_day_seven_20261125/capture_25.parquet")]
    )
    assert not panel.duplicated(["ticker", "decision_ms"]).any()
    panel["day"] = (panel.decision_ms - START) // DAY
    data = actions(panel)

    def fit_to(day, end, penalty):
        past = data.loc[
            data.day.lt(day) & data.settlement_recv_ms.lt(START + day * DAY) & data.hybrid.notna()
        ]
        future = data.loc[data.day.between(day, end)]
        assert set(past.ticker).isdisjoint(future.ticker)
        models = fit_models(past, penalty)
        return models, score(models, future)

    candidates = []
    for penalty in [30, 100, 300]:
        folds = [fit_to(day, day, penalty)[1] for day in (1, 2)]
        for gate in [0.01, 0.03, 0.05]:
            pnl = [
                select(fold, gate)
                .loc[lambda orders: orders.settlement_recv_ms.lt(START + 3 * DAY), "hybrid"]
                .sum()
                for fold in folds
            ]
            candidates.append((min(pnl), sum(pnl), penalty, gate))
    _, _, penalty, gate = max(candidates)
    models, scored = fit_to(3, 4, penalty)
    test = select(scored, gate)
    dest = ART / "spike_action_value"
    dest.mkdir(exist_ok=True)
    joblib.dump({"models": models, "gate": gate}, dest / "policy.joblib")
    test.to_parquet(dest / "test_orders.parquet", index=False)
    print("Penalty, entry threshold:", penalty, gate)
    for day, group in test.groupby("day"):
        print("Nov", 20 + day, "attempts", len(group))
        for mode in ["quote", "print", "hybrid"]:
            filled = group.loc[group[mode + "_fill"], mode]
            print(
                mode,
                round(filled.sum(), 4),
                "scored",
                filled.count(),
                "unresolved",
                filled.isna().sum(),
            )
        print(group.groupby("follow").hybrid.agg(["size", "sum"]))
    print("Validation scores (worst day, total, penalty, gate)", sorted(candidates, reverse=True))


if __name__ == "__main__":
    main()
