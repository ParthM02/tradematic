"""Replay settlement entries that use the observed portion of the final minute."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from .settlement_replay import (
    FEE,
    MAX_BOOK_AGE,
    MAX_SPREAD,
    MIN_EDGE,
    TICK_DELAY,
    attach_recorded_books,
    attach_recorded_results,
    evaluate,
    market_windows,
    recorded_markets,
)

SECOND = 1_000
WINDOW_SECONDS = 60
CHECKPOINTS = (45, 30, 15)
MAX_SPOT_AGE = 2_000
VOL_SECONDS = 300
MIN_RETURNS = 200
BASIS_SD = 0.0002
SPOT_WEIGHT = 0.5
POLICIES = ("current_spot", "partial_average")


def second_mids(ticks, max_age_ms=MAX_SPOT_AGE):
    """One-second midpoint samples using prices received strictly before each sample clock."""
    eligible = ticks.loc[
        ticks.recv.ge(ticks.ts)
        & ticks.bid.gt(0)
        & np.isfinite(ticks.ask)
        & ticks.ask.ge(ticks.bid),
        ["recv", "ts", "bid", "ask"],
    ].sort_values("recv", kind="stable")
    # An older source update arriving late cannot roll the spot book back.
    eligible = eligible.loc[eligible.ts.ge(eligible.ts.cummax())]
    if eligible.empty:
        return pd.Series(dtype=float)
    recv = eligible.recv.to_numpy(dtype="int64")
    clocks = np.arange((recv[0] // SECOND + 1) * SECOND, recv[-1] + 1, SECOND)
    i = np.searchsorted(recv, clocks, side="left") - 1
    age = clocks - eligible.ts.to_numpy()[i]
    mid = (eligible.bid.to_numpy()[i] + eligible.ask.to_numpy()[i]) / 2
    return pd.Series(np.where(age <= max_age_ms, mid, np.nan), index=clocks)


def spot_estimates(rows, mids):
    """Standardized distances for a snapshot and a partial settlement-window average."""
    estimates = pd.DataFrame(index=rows.index, columns=["spot_z", "snapshot_z"], dtype=float)
    anchor = mids.rolling(WINDOW_SECONDS).mean()
    sigma = np.sqrt(np.log(mids).diff().pow(2).rolling(VOL_SECONDS, min_periods=MIN_RETURNS).mean())
    for time_left, group in rows.groupby("seconds_left"):
        k = WINDOW_SECONDS - time_left
        at = group.decision_ms
        start = anchor.reindex(group.open_ms).to_numpy()
        now = mids.reindex(at).to_numpy()
        observed = mids.rolling(k).sum().reindex(at).to_numpy()
        expected = (observed + time_left * now) / WINDOW_SECONDS
        # In a driftless price random walk, successive shocks have weights
        # r/60, (r-1)/60, ..., 1/60 in the projected 60-second mean.
        variance_weight = time_left * (time_left + 1) * (2 * time_left + 1) / 6
        spot_sd = now * sigma.reindex(at).to_numpy() * np.sqrt(variance_weight) / WINDOW_SECONDS
        scale = np.hypot(spot_sd, start * BASIS_SD)
        estimates.loc[group.index, "spot_z"] = (expected - start) / scale
        estimates.loc[group.index, "snapshot_z"] = np.where(
            np.isfinite(observed),
            (now - start) / scale,
            np.nan,
        )
    return estimates


def last_minute_panel(directory):
    markets = market_windows(recorded_markets(directory))
    rows = markets.merge(pd.DataFrame({"seconds_left": CHECKPOINTS}), how="cross")
    rows["decision_ms"] = rows.close_ms - rows.seconds_left * SECOND
    rows[["spot_z", "snapshot_z"]] = np.nan
    ticks = pd.read_parquet(
        directory / "cb_ticker.parquet",
        columns=[
            "product",
            "ts",
            "recv",
            "bid",
            "ask",
        ],
    )
    for asset, group in rows.groupby("asset"):
        mids = second_mids(ticks.loc[ticks["product"].eq(f"{asset}-USD")])
        rows.loc[group.index, ["spot_z", "snapshot_z"]] = spot_estimates(group, mids)
    rows = attach_recorded_books(rows, directory)
    # Hold the blend constant to isolate the effect of the partial average.
    rows["current_spot"] = (1 - SPOT_WEIGHT) * rows.midpoint + SPOT_WEIGHT * ndtr(rows.snapshot_z)
    rows["partial_average"] = (1 - SPOT_WEIGHT) * rows.midpoint + SPOT_WEIGHT * ndtr(rows.spot_z)
    return attach_recorded_results(rows, directory)


def checkpoint_coverage(rows, source):
    return (
        rows.assign(
            spot_ready=rows.spot_z.notna(),
            two_sided_book=rows.midpoint.notna(),
            forecast_ready=rows.partial_average.notna(),
            contract=1,
        )
        .groupby(["asset", "seconds_left"], as_index=False)[
            ["contract", "spot_ready", "two_sided_book", "forecast_ready"]
        ]
        .sum()
        .rename(columns={"contract": "contracts"})
        .assign(source=source)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output already exists")
    captures = {}
    for path in args.recording:
        directory = path / "parquet" if (path / "parquet").is_dir() else path
        source = directory.parent.name if directory.name == "parquet" else directory.name
        if source in captures or source == "historical":
            parser.error(f"invalid or duplicate recording name {source}")
        captures[source] = directory

    decisions, results, forecasts, coverage = [], [], [], []
    for source, directory in captures.items():
        rows = last_minute_panel(directory)
        trades, metrics, scores = evaluate(rows, source, POLICIES)
        decisions.append(trades)
        results.extend(metrics)
        forecasts.extend(scores)
        coverage.append(checkpoint_coverage(rows, source))

    args.output.mkdir(parents=True)
    metrics = pd.DataFrame(results)
    metrics.to_csv(args.output / "results.csv", index=False)
    pd.DataFrame(forecasts).to_csv(args.output / "forecasts.csv", index=False)
    pd.concat(coverage, ignore_index=True).to_csv(args.output / "coverage.csv", index=False)
    pd.concat(decisions, ignore_index=True).to_parquet(
        args.output / "decisions.parquet", index=False
    )
    config = {
        "recordings": {name: str(path) for name, path in captures.items()},
        "checkpoints_seconds_left": CHECKPOINTS,
        "basis_sd": BASIS_SD,
        "spot_weight": SPOT_WEIGHT,
        "max_spot_age_ms": MAX_SPOT_AGE,
        "max_book_age_ms": MAX_BOOK_AGE,
        "volatility_seconds": VOL_SECONDS,
        "minimum_returns": MIN_RETURNS,
        "fee": FEE,
        "min_edge": MIN_EDGE,
        "max_spread": MAX_SPREAD,
        "delay_ms": TICK_DELAY,
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    columns = [
        "source",
        "policy",
        "scenario",
        "ready",
        "signals",
        "fills",
        "scored",
        "pnl_per_fill",
    ]
    print(metrics.loc[metrics.segment.eq("all"), columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
