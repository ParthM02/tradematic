"""Compare Coinbase OHLCV bar lengths on the same 15-minute entries."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .fifteen_minute_own_asset import BASE, NOVEMBER, OHLCV, laptop_bars, minute_bars, pi_bars
from .fifteen_minute_signal import HORIZONS, LAPTOP, PI, ROOTS, decisions, split_study
from .passive_settlement import tick_inputs
from .settlement_replay import MAX_SPOT_AGE, MINUTE, history_panel

LENGTHS = (1, 2, 3, 5, 10, 15)
MODES = ("rolling", "aligned")
FIELDS = ("body", "range", "close_location", "volume_surprise")
SIGNED_FIELDS = ("body", "close_location")


def named_features(mode, length):
    return [f"{mode}_{length}m_{name}" for name in FIELDS]


FAMILIES = {"baseline": BASE}
for bar_mode in MODES:
    for minutes in LENGTHS:
        # One-minute clocks are already aligned, so both constructions coincide.
        if bar_mode == "aligned" and minutes == 1:
            continue
        FAMILIES[f"{bar_mode}_{minutes}m"] = [*BASE, *named_features(bar_mode, minutes)]
FAMILIES["all_rolling"] = [
    *BASE,
    *(name for minutes in LENGTHS for name in named_features("rolling", minutes)),
]


def bar_statistics(minute, length):
    # Index is the completed bar's right edge. Full underlying coverage is required.
    opened = minute.open.shift(length - 1)
    high = minute.high.rolling(length).max()
    low = minute.low.rolling(length).min()
    closed = minute.close
    volume = minute.volume.where(minute.volume.ge(0)).rolling(length).sum()
    returns = np.log(minute.close).diff()
    past_sigma = returns.pow(2).rolling(60, min_periods=45).mean().pow(0.5).shift(length)
    scale = past_sigma.clip(lower=1e-6) * np.sqrt(length)
    typical_volume = minute.volume.where(minute.volume.gt(0)).rolling(60, min_periods=45).median()
    typical_volume = typical_volume.shift(length) * length
    width = high - low
    location = (2 * closed - high - low) / width.where(width.gt(0))
    complete = (
        minute[["open", "close", "high", "low"]]
        .notna()
        .all(axis=1)
        .rolling(length)
        .sum()
        .eq(length)
    )
    out = pd.DataFrame(
        {
            "body": (np.log(closed / opened) / scale).clip(-8, 8),
            "range": (np.log(high / low) / scale).clip(0, 12),
            "close_location": location.mask(width.eq(0), 0).clip(-1, 1),
            "volume_surprise": np.log1p(volume / typical_volume).clip(0, 6),
        }
    ).where(complete)
    out.index = out.index + MINUTE
    if "last_ts" in minute:
        age = out.index.to_numpy() - minute.last_ts.to_numpy()
        out.loc[~np.isfinite(age) | (age > MAX_SPOT_AGE)] = np.nan
    return out


def clocks_at(decision, mode, length):
    step = MINUTE * length
    return decision if mode == "rolling" else (decision // step) * step


def add_bars(orders, bars):
    parts = []
    for asset, group in orders.groupby("asset"):
        source = bars.loc[bars.asset.eq(asset)].set_index("start_ms").sort_index()
        if source.empty:
            raise ValueError(f"Missing Coinbase bars for {asset}")
        source = source.reindex(np.arange(source.index.min(), source.index.max() + MINUTE, MINUTE))
        valid = source[["open", "close", "high", "low"]].gt(0).all(axis=1) & source.high.ge(
            source.low
        )
        source.loc[~valid, OHLCV] = np.nan
        columns = {}
        for length in LENGTHS:
            stats = bar_statistics(source, length)
            for mode in MODES:
                if mode == "aligned" and length == 1:
                    continue
                clocks = clocks_at(group.decision_ms.to_numpy(), mode, length)
                matched = stats.reindex(clocks)
                for key, name in zip(FIELDS, named_features(mode, length), strict=True):
                    values = matched[key].to_numpy()
                    columns[name] = (
                        values * group.side.to_numpy() if key in SIGNED_FIELDS else values
                    )
        parts.append(pd.concat([group, pd.DataFrame(columns, index=group.index)], axis=1))
    return pd.concat(parts).sort_index(kind="stable").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--pi-bars", type=Path, default=PI / "parquet_own_asset" / "coinbase_bars.parquet"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    historical = add_bars(decisions(history_panel(ROOTS, HORIZONS)), minute_bars(ROOTS))
    nov = add_bars(decisions(history_panel([NOVEMBER], HORIZONS)), minute_bars([NOVEMBER]))
    laptop = add_bars(decisions(tick_inputs(LAPTOP, LAPTOP, HORIZONS)), laptop_bars(LAPTOP))
    pi = add_bars(
        decisions(tick_inputs(PI / "parquet_hourly", PI / "parquet_shock", HORIZONS)),
        pi_bars(PI, args.pi_bars),
    )
    venues = [
        ("nov_09_15_displayed", nov, "displayed", None),
        ("nov_09_15_next_minute", nov, "next_minute", None),
        ("laptop", laptop, "100ms", LAPTOP),
        ("pi", pi, "100ms", PI / "parquet_shock"),
    ]
    with threadpool_limits(limits=3):
        validation, result, orders, scores = split_study(
            historical, venues, quoted=True, families=FAMILIES
        )
    args.output.mkdir(parents=True)
    validation.to_csv(args.output / "validation.csv", index=False)
    result.to_csv(args.output / "summary.csv", index=False)
    scores.to_csv(args.output / "forecast_scores.csv", index=False)
    orders.to_parquet(args.output / "decisions.parquet", index=False)
    (
        orders.dropna(subset=["pnl_at_limit"])
        .groupby(["family", "period", "asset"])
        .pnl_at_limit.agg(["count", "mean", "sum"])
        .to_csv(args.output / "by_asset.csv")
    )
    late = result.loc[
        result.period.isin(["nov_09_15_displayed", "nov_09_15_next_minute", "laptop", "pi"])
    ]
    print(late.pivot(index="family", columns="period", values="pnl_at_limit").round(3).to_string())


if __name__ == "__main__":
    main()
