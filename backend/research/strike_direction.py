"""Forecast whether a recorded strike-crossing spike wins at settlement.

The training and holdout Parquet files contain the first eligible crossing per
contract and expiry band. A missing holdout settlement leaves its prediction
in the output and excludes it from scoring.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .expiry_flip import before_ticks

MARKET = ["market_logit"]
STRIKE = [
    *MARKET,
    "log_seconds_left",
    "log_clearance",
    "clearance_time_interaction",
    "eth",
    "sol",
]
TAPE = [
    *STRIKE,
    "settlement_margin_in_volatility",
    "spike_in_volatility",
    "prior_trend_in_volatility",
]
MODELS = {"calibrated_market": MARKET, "strike_and_time": STRIKE, "strike_and_tape": TAPE}
FEATURE_COVERAGE = [
    "settlement_margin_in_volatility",
    "spike_in_volatility",
    "prior_trend_in_volatility",
]
SECOND = 1_000


def spot_features(tape, decision, sign):
    clocks = decision[:, None] + np.arange(-60 * SECOND, 1, SECOND)
    prices, ages = before_ticks(tape, clocks)
    prices[ages > 2 * SECOND] = np.nan
    log_price = np.log(prices)
    returns = 10_000 * np.diff(log_price, axis=1)
    # Up to the last completed second before the trigger, excluding the spike itself.
    before = returns[:, :-1]
    usable = np.isfinite(before).sum(axis=1) >= 30
    volatility = np.full(len(decision), np.nan)
    volatility[usable] = np.maximum(np.nanstd(before[usable], axis=1, ddof=1), 0.2)
    shock = returns[:, -1] * sign
    trend = 10_000 * (log_price[:, -2] - log_price[:, -32]) * sign
    return shock / volatility, trend / (volatility * np.sqrt(30))


def enrich(signals, recordings):
    rows = signals.copy()
    rows[FEATURE_COVERAGE[1:]] = np.nan
    starts = [start for start, _ in recordings]
    if rows.decision_ms.min() < starts[0]:
        raise ValueError("No recording for the earliest signal")
    ends = [*starts[1:], int(rows.decision_ms.max()) + 1]
    for (start, root), end in zip(recordings, ends, strict=True):
        group = rows.loc[rows.decision_ms.ge(start) & rows.decision_ms.lt(end)]
        if group.empty:
            continue
        tape = pd.read_parquet(
            root / "cb_ticker.parquet", columns=["product", "ts", "recv", "bid", "ask"]
        )
        tape = tape.loc[
            tape.recv.ge(tape.ts) & tape.bid.gt(0) & tape.ask.ge(tape.bid) & np.isfinite(tape.ask)
        ].sort_values(["recv", "ts"], kind="stable")
        tape = tape.loc[tape.ts.ge(tape.groupby("product", sort=False).ts.cummax())]
        tape = tape.drop_duplicates(["product", "recv"], keep="last")
        for asset, batch in group.groupby("asset"):
            spot = tape.loc[tape["product"].eq(f"{asset}-USD")]
            if spot.empty:
                raise ValueError(f"No {asset} spot observations in {root}")
            sign = np.where(batch.side.eq("yes"), 1, -1)
            shock, trend = spot_features(spot, batch.decision_ms.to_numpy(), sign)
            rows.loc[batch.index, "spike_in_volatility"] = shock
            rows.loc[batch.index, "prior_trend_in_volatility"] = trend

    clearance = np.log1p(rows.overshoot_bps.clip(lower=0))
    time = np.log(rows.seconds_left)
    return rows.assign(
        market_logit=logit(rows.book_same_side.clip(0.005, 0.995)),
        log_seconds_left=time,
        log_clearance=clearance,
        clearance_time_interaction=clearance * time,
        eth=rows.asset.eq("ETH"),
        sol=rows.asset.eq("SOL"),
        settlement_margin_in_volatility=rows.normalized_projected_margin,
    )


def forecasts(train, holdout):
    # Signals in different time bands can share one settlement label.
    weights = 1 / train.groupby("ticker").won.transform("size")
    weights *= len(weights) / weights.sum()
    fitted = {}
    output = holdout.assign(venue_midpoint=holdout.book_same_side)
    for name, features in MODELS.items():
        model = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=0.25),
        )
        model.fit(train[features], train.won, logisticregression__sample_weight=weights)
        output[name] = model.predict_proba(holdout[features])[:, 1]
        imputer, scaler, logistic = model.steps[0][1], model.steps[1][1], model.steps[2][1]
        fitted[name] = {
            "input_features": features,
            "transformed_features": imputer.get_feature_names_out().tolist(),
            "median_imputation": imputer.statistics_.tolist(),
            "standard_scaler_mean": scaler.mean_.tolist(),
            "standard_scaler_scale": scaler.scale_.tolist(),
            "coefficients": logistic.coef_[0].tolist(),
            "intercept": float(logistic.intercept_[0]),
        }
    return output, fitted


def score(predictions):
    predictions = predictions.dropna(subset=["won"])
    summary, confidence = [], []
    for name in ["venue_midpoint", *MODELS]:
        y, p = predictions.won, predictions[name]
        label = np.where(p.gt(0.5), y, np.where(p.lt(0.5), 1 - y, 0.5))
        summary.append(
            {
                "model": name,
                "signals": len(y),
                "contracts": predictions.ticker.nunique(),
                "brier": brier_score_loss(y, p) if len(y) else np.nan,
                "log_loss": log_loss(y, p, labels=[0, 1]) if len(y) else np.nan,
                "auc": roc_auc_score(y, p) if y.nunique() == 2 else np.nan,
                "accuracy": label.mean() if len(label) else np.nan,
            }
        )
        for bucket, selected, outcome in [
            ("reverse_60pct", p.le(0.4), 1 - y),
            ("follow_60pct", p.ge(0.6), y),
        ]:
            confidence.append(
                {
                    "model": name,
                    "bucket": bucket,
                    "signals": int(selected.sum()),
                    "correct": int(outcome[selected].sum()),
                    "accuracy": outcome[selected].mean(),
                }
            )
    return pd.DataFrame(summary), pd.DataFrame(confidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument(
        "--recording",
        action="append",
        nargs=2,
        metavar=("START_UTC", "PARQUET_DIR"),
        required=True,
        help="Use this spot tape from START_UTC until the next recording starts",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    recordings = sorted(
        (pd.to_datetime(start, utc=True).value // 1_000_000, Path(path))
        for start, path in args.recording
    )
    train = pd.read_parquet(args.training).dropna(subset=["won"])
    test = pd.read_parquet(args.holdout)
    if train.close_ms.max() >= test.decision_ms.min() or set(train.ticker).intersection(
        test.ticker
    ):
        parser.error("training settlements must precede holdout signals and use distinct contracts")
    merged = pd.concat([train.assign(holdout=False), test.assign(holdout=True)], ignore_index=True)
    features = enrich(merged, recordings)
    predictions, parameters = forecasts(
        features.loc[~features.holdout], features.loc[features.holdout]
    )
    metrics, confidence = score(predictions)

    args.output.mkdir(parents=True)
    predictions.to_parquet(args.output / "predictions.parquet", index=False)
    metrics.to_csv(args.output / "metrics.csv", index=False)
    confidence.to_csv(args.output / "confidence.csv", index=False)
    (args.output / "fit.json").write_text(
        json.dumps(
            {
                "training_signals": len(train),
                "training_contracts": train.ticker.nunique(),
                "training": str(args.training),
                "holdout": str(args.holdout),
                "models": parameters,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(metrics.round(4).to_string(index=False))
    print(confidence.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
