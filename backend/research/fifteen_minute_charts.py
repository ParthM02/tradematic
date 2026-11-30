"""Represent six 20-candle Coinbase charts with causal shape features."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .fifteen_minute_bar_lengths import LENGTHS, add_bars, clocks_at, named_features
from .fifteen_minute_own_asset import BASE, NOVEMBER, OHLCV, laptop_bars, minute_bars, pi_bars
from .fifteen_minute_signal import HORIZONS, LAPTOP, PI, ROOTS, decisions, split_study
from .passive_settlement import tick_inputs
from .settlement_replay import MAX_SPOT_AGE, MINUTE, history_panel

COUNT = 20
SHAPE = (
    "trend",
    "trend_fit",
    "recent_trend",
    "structure",
    "position",
    "breakout",
    "pullback",
    "compression",
    "volume_change",
    "candle_pressure",
)
DIRECTIONAL = {
    "trend",
    "recent_trend",
    "structure",
    "position",
    "breakout",
    "pullback",
    "candle_pressure",
}
LABELS = {f"chart_{length}m": length for length in LENGTHS}
LABELS["rolling_chart_3m"] = 3
RAW = [f"raw_3m_{field}{i}" for field in "ohlc" for i in range(COUNT)]


def chart_fields(label):
    return [f"{label}_{key}" for key in SHAPE]


SINGLE = [name for n in LENGTHS for name in named_features("rolling" if n == 1 else "aligned", n)]
ALL_CHARTS = [name for length in LENGTHS for name in chart_fields(f"chart_{length}m")]
FAMILIES = {
    "baseline": BASE,
    "last_candle_each_interval": [*BASE, *SINGLE],
    "rolling_3m_chart": [*BASE, *chart_fields("rolling_chart_3m")],
    "all_charts": [*BASE, *ALL_CHARTS],
    "charts_only": ["side", "minutes_left", *ALL_CHARTS],
    "raw_3m_candle_sequence": [*BASE, *RAW],
}


def candles(source, length):
    bars = pd.DataFrame(
        {
            "open": source.open.shift(length - 1),
            "high": source.high.rolling(length).max(),
            "low": source.low.rolling(length).min(),
            "close": source.close,
            "volume": source.volume.where(source.volume.ge(0)).rolling(length).sum(),
        }
    )
    bars.index = bars.index + MINUTE
    if "last_ts" in source:
        age = bars.index.to_numpy() - source.last_ts.to_numpy()
        bars.loc[~np.isfinite(age) | (age > MAX_SPOT_AGE)] = np.nan
    return bars


def chart_window(bar, end, length):
    edges = end[:, None] - np.arange(COUNT - 1, -1, -1) * length * MINUTE
    return bar.reindex(edges.ravel()).to_numpy().reshape(len(end), COUNT, len(OHLCV))


def chart_shape(window):
    opened, high, low, close, volume = window.transpose(2, 0, 1)
    ready = np.isfinite(window).all(axis=(1, 2))
    floor = low.min(axis=1)
    ceiling = high.max(axis=1)
    scale = np.maximum(ceiling - floor, 1e-9)
    standardized = (close - floor[:, None]) / scale[:, None]
    clock = np.arange(COUNT) - (COUNT - 1) / 2
    center = standardized - standardized.mean(axis=1, keepdims=True)
    covariance = center @ clock
    norm = np.sqrt((center**2).sum(axis=1) * np.dot(clock, clock))
    trend = covariance * (COUNT - 1) / np.dot(clock, clock)
    old_high, old_low = high[:, :-3].max(axis=1), low[:, :-3].min(axis=1)
    last = close[:, -1]
    compression = np.median((high - low)[:, -5:], axis=1) / np.maximum(
        np.median((high - low)[:, :-5], axis=1), 1e-9
    )
    third = volume[:, -3:].mean(axis=1) / np.maximum(volume[:, :-3].mean(axis=1), 1e-9)
    result = {
        "trend": trend,
        "trend_fit": np.divide(covariance, norm, out=np.zeros_like(norm), where=norm > 0) ** 2,
        "recent_trend": standardized[:, -1] - standardized[:, -5],
        "structure": np.mean(np.sign(np.diff(high, axis=1)) + np.sign(np.diff(low, axis=1)), axis=1)
        / 2,
        "position": 2 * standardized[:, -1] - 1,
        "breakout": (np.maximum(last - old_high, 0) - np.maximum(old_low - last, 0)) / scale,
        "pullback": np.where(trend >= 0, last - ceiling, last - floor) / scale,
        "compression": np.log1p(compression).clip(0, 6),
        "volume_change": np.log1p(third).clip(0, 6),
        "candle_pressure": np.mean(
            ((close - opened) / np.maximum(high - low, 1e-9))[:, -5:], axis=1
        ),
    }
    result = {key: np.where(ready, x, np.nan) for key, x in result.items()}
    raw = (window[:, :, :4].transpose(0, 2, 1) - opened[:, 0, None, None]) / scale[:, None, None]
    return result, np.where(ready[:, None], raw.reshape(len(window), COUNT * 4), np.nan), ready


def add_charts(orders, bars):
    baseline = add_bars(orders, bars)
    baseline = baseline[[*orders.columns, *SINGLE]].copy()
    parts = []
    for asset, g in baseline.groupby("asset"):
        source = bars.loc[bars.asset.eq(asset)].set_index("start_ms").sort_index()
        source = source.reindex(np.arange(source.index.min(), source.index.max() + MINUTE, MINUTE))
        valid = source[["open", "close", "high", "low"]].gt(0).all(axis=1) & source.high.ge(
            source.low
        )
        source.loc[~valid, OHLCV] = np.nan
        side = g.side.to_numpy()
        columns = {}
        required = np.ones(len(g), dtype=bool)
        for label, length in LABELS.items():
            mode = "rolling" if label.startswith("rolling") else "aligned"
            clocks = clocks_at(g.decision_ms.to_numpy(), mode, length)
            unique, index = np.unique(clocks, return_inverse=True)
            features, raw, ready = chart_shape(
                chart_window(candles(source, length), unique, length)
            )
            for key, values in features.items():
                oriented = values[index] * side if key in DIRECTIONAL else values[index]
                columns[f"{label}_{key}"] = oriented.astype("float32")
            required &= ready[index]
            if mode == "rolling":
                for i, name in enumerate(RAW):
                    columns[name] = (raw[index, i] * side).astype("float32")
        group = pd.concat([g, pd.DataFrame(columns, index=g.index)], axis=1)
        parts.append(group.loc[required])
    return pd.concat(parts).sort_index(kind="stable").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    datasets = [
        ("archive", decisions(history_panel(ROOTS, HORIZONS)), minute_bars(ROOTS)),
        ("november", decisions(history_panel([NOVEMBER], HORIZONS)), minute_bars([NOVEMBER])),
        ("laptop", decisions(tick_inputs(LAPTOP, LAPTOP, HORIZONS)), laptop_bars(LAPTOP)),
        (
            "pi",
            decisions(tick_inputs(PI / "parquet_hourly", PI / "parquet_shock", HORIZONS)),
            pi_bars(PI, PI / "parquet_own_asset" / "coinbase_bars.parquet"),
        ),
    ]
    coverage = []
    prepared = {}
    for name, rows, bars in datasets:
        prepared[name] = add_charts(rows, bars)
        coverage.append(
            {"period": name, "candidate_sides": len(rows), "complete": len(prepared[name])}
        )
        print(coverage[-1], flush=True)
    del datasets
    venues = [
        ("nov_09_15_displayed", prepared["november"], "displayed", None),
        ("nov_09_15_next_minute", prepared["november"], "next_minute", None),
        ("laptop", prepared["laptop"], "100ms", LAPTOP),
        ("pi", prepared["pi"], "100ms", PI / "parquet_shock"),
    ]
    with threadpool_limits(limits=3):
        validation, replays, actions, forecasts = split_study(
            prepared["archive"], venues, quoted=True, families=FAMILIES
        )
    args.output.mkdir(parents=True)
    validation.to_csv(args.output / "validation.csv", index=False)
    replays.to_csv(args.output / "summary.csv", index=False)
    forecasts.to_csv(args.output / "forecast_scores.csv", index=False)
    pd.DataFrame(coverage).to_csv(args.output / "coverage.csv", index=False)
    actions.to_parquet(args.output / "decisions.parquet", index=False)
    print(
        replays.pivot(index="family", columns="period", values="pnl_at_limit").round(3).to_string()
    )


if __name__ == "__main__":
    main()
