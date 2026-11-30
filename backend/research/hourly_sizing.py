"""Compare fixed and dynamic position sizes on the same frozen hourly orders."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .settlement_replay import FEE

RULES = ("flat_shares", "flat_cash", "edge_weighted", "kelly_weighted", "calibrated_kelly")


def inputs(root):
    ladder = pd.read_parquet(root / "hourly_ladder_20261119" / "decisions.parquet")
    spot = ladder.loc[ladder.policy.eq("spot_distribution")]
    history = spot.loc[spot.source.eq("historical")]
    holdout = pd.read_parquet(root / "hourly_holdout_nov09_16" / "decisions.parquet")
    saved = spot.loc[spot.scenario.eq("100ms_limit"), ["ticker", "decision_ms", "edge", "limit"]]
    venue = pd.read_parquet(root / "hourly_execution_20261119" / "decisions.parquet")
    venue = venue.loc[venue.execution.eq("venue_100ms")]
    venue = venue.rename(columns={"pnl": "net_pnl", "entry": "fill_price", "win": "payout"})
    venue = venue.merge(saved, on=["ticker", "decision_ms", "limit"], validate="one_to_one")
    if len(venue) != len(saved):
        raise ValueError("The venue replay and frozen hourly decisions do not match")
    return {
        "july_aug_displayed": history.loc[history.scenario.eq("displayed")],
        "july_aug_next_minute": history.loc[history.scenario.eq("next_minute_limit")],
        "nov_09_15_displayed": holdout.loc[holdout.scenario.eq("displayed")],
        "nov_09_15_next_minute": holdout.loc[holdout.scenario.eq("next_minute_limit")],
        "nov_17_19_venue_100ms": venue,
    }


def features(rows):
    cost = rows.limit + FEE
    predicted = cost + rows.edge
    return np.stack([logit(cost.clip(0.001, 0.999)), logit(predicted.clip(0.001, 0.999))], axis=1)


def scores(rows, calibrator):
    cost = rows.limit + FEE
    variance = cost * (1 - cost)
    adjusted = calibrator.predict_proba(features(rows))[:, 1] - cost
    return {
        "flat_shares": np.ones(len(rows)),
        "flat_cash": 1 / cost,
        "edge_weighted": rows.edge,
        "kelly_weighted": rows.edge / variance,
        "calibrated_kelly": np.maximum(adjusted, 0) / variance,
    }


def evaluate(rows, multipliers):
    data = rows.assign(multiplier=multipliers).sort_values("close_ms")
    cost = data.fill_price + FEE
    pnl = data.net_pnl * data.multiplier
    actual_cost = (cost * data.multiplier).sum()
    equal_cash_pnl = pnl.sum() * cost.sum() / actual_cost
    limit_cost = data.limit + FEE
    at_limit = ((data.payout - limit_cost) * data.multiplier).sum()
    at_limit *= limit_cost.sum() / (limit_cost * data.multiplier).sum()
    sequence = pnl.groupby(data.close_ms).sum().cumsum()
    drawdown = sequence.clip(lower=0).cummax() - sequence
    return {
        "fills": len(data),
        "win_rate": data.payout.mean(),
        "cash_spent": actual_cost,
        "net_pnl": pnl.sum(),
        "roi": pnl.sum() / actual_cost,
        "pnl_normalized_to_flat_spend": equal_cash_pnl,
        "pnl_at_limit_normalized_to_flat_spend": at_limit,
        "max_realized_drawdown": drawdown.max(),
        "max_realized_drawdown_normalized": drawdown.max() * cost.sum() / actual_cost,
        "fill_pnl_size_correlation": data.multiplier.corr(data.net_pnl)
        if data.multiplier.nunique() > 1
        else np.nan,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("backend/research/artifacts"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    data = {k: g.dropna(subset=["net_pnl"]).copy() for k, g in inputs(args.artifacts).items()}
    development = data["july_aug_next_minute"]
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1))
    model.fit(features(development), development.payout)
    scales = {k: np.mean(s) for k, s in scores(development, model).items()}
    summaries = []
    decisions = []
    for period, rows in data.items():
        for rule, raw in scores(rows, model).items():
            size = np.clip(raw / scales[rule], 0.25, 3) if scales[rule] > 0 else np.ones(len(rows))
            data_for_rule = rows.assign(rule=rule, period=period, multiplier=size)
            decisions.append(data_for_rule)
            summaries.append({"period": period, "rule": rule, **evaluate(rows, size)})
    out = pd.DataFrame(summaries)
    args.output.mkdir(parents=True)
    out.to_csv(args.output / "summary.csv", index=False)
    pd.concat(decisions, ignore_index=True).to_parquet(
        args.output / "decisions.parquet", index=False
    )
    key = [
        "period",
        "rule",
        "fills",
        "win_rate",
        "pnl_normalized_to_flat_spend",
        "roi",
        "max_realized_drawdown_normalized",
    ]
    print(out[key].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
