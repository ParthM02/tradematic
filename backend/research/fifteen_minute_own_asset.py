"""Ablate own-asset path, volatility, and volume features in the 15-minute signal."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .fifteen_minute_signal import FEATURES, HORIZONS, LAPTOP, PI, ROOTS, decisions, split_study
from .passive_settlement import tick_inputs
from .settlement_replay import ASSETS, MAX_SPOT_AGE, MINUTE, history_panel, utc_ms

NOVEMBER = Path("backend/data/fifteen_minute_holdout_nov09_16")
OHLCV = ["open", "high", "low", "close", "volume"]
PATH = ["path_efficiency", "path_occupancy", "path_location", "anchor_crossings"]
VOL = ["vol_ratio_5_60", "jump_concentration", "range_vs_vol"]
FLOW = ["volume_surprise", "volume_pressure", "volume_pressure_change"]
SIGNED = [
    "path_efficiency",
    "path_occupancy",
    "path_location",
    "volume_pressure",
    "volume_pressure_change",
]
BASE = FEATURES["coinbase"]
FAMILIES = {
    "baseline": BASE,
    "price_path": [*BASE, *PATH],
    "volatility": [*BASE, *VOL],
    "volume": [*BASE, *FLOW],
    "all_own_asset": [*BASE, *PATH, *VOL, *FLOW],
}


def trade_bars(tape):
    frame = tape.dropna(subset=["ts", "recv", "price", "size", "trade_id"]).copy()
    frame["start_ms"] = (frame.ts.astype("int64") // MINUTE) * MINUTE
    frame = frame.loc[
        frame.recv.ge(frame.ts)
        & frame.recv.lt(frame.start_ms + MINUTE)
        & frame.price.gt(0)
        & frame["size"].gt(0)
    ].sort_values(["ts", "recv"], kind="stable")
    frame = frame.drop_duplicates(["asset", "trade_id"])
    return frame.groupby(["asset", "start_ms"], as_index=False).agg(
        open=("price", "first"),
        high=("price", "max"),
        low=("price", "min"),
        close=("price", "last"),
        volume=("size", "sum"),
        last_ts=("ts", "last"),
    )


def laptop_bars(root):
    cols = ["product", "ts", "recv", "price", "last_size", "trade_id"]
    data = pd.read_parquet(root / "cb_ticker.parquet", columns=cols).rename(
        columns={"last_size": "size"}
    )
    return trade_bars(data.assign(asset=data["product"].str.split("-").str[0]))


def pi_bars(root, cache):
    if cache.is_file():
        return pd.read_parquet(cache)
    from backend.recorder.convert import _iso_ms
    from backend.recorder.records import hour_files, iter_records

    rows = []
    files = hour_files(root, "coinbase")
    if not files:
        raise ValueError(f"No Coinbase recorder hours in {root}")
    for path in files:
        values = []
        for r in iter_records(path):
            if r["type"] != "ticker":
                continue
            d = r["data"]
            if d.get("last_size") and d.get("time") and d.get("trade_id") is not None:
                values.append(
                    (
                        d["product_id"].split("-")[0],
                        _iso_ms(d["time"]),
                        r["recv_ns"] // 1_000_000,
                        float(d["price"]),
                        float(d["last_size"]),
                        d["trade_id"],
                    )
                )
        if values:
            rows.append(
                trade_bars(
                    pd.DataFrame(
                        values,
                        columns=["asset", "ts", "recv", "price", "size", "trade_id"],
                    )
                )
            )
    result = pd.concat(rows, ignore_index=True)
    if result.duplicated(["asset", "start_ms"]).any():
        raise ValueError("Overlapping Coinbase hours")
    cache.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(cache, index=False)
    return result


def minute_bars(roots):
    result = []
    for asset in ASSETS:
        bars = pd.concat(
            [
                pd.read_csv(
                    root / "coinbase" / f"{asset.lower()}usd_m1_bars_coinbase.csv",
                    usecols=["dt", *OHLCV],
                )
                for root in roots
            ],
            ignore_index=True,
        )
        bars["start_ms"] = utc_ms(bars.dt)
        result.append(bars.assign(asset=asset).drop_duplicates("start_ms"))
    return pd.concat(result, ignore_index=True)


def expand_features(rows, bars):
    frame = rows.copy()
    bars = bars.set_index("start_ms").sort_index()
    bars = bars.reindex(np.arange(bars.index.min(), bars.index.max() + MINUTE, MINUTE))
    valid = bars[["open", "high", "low", "close"]].gt(0).all(axis=1) & bars.high.ge(bars.low)
    bars.loc[~valid, OHLCV] = np.nan
    r = np.log(bars.close).diff()
    recent = r.pow(2).rolling(5).mean()
    slow = r.pow(2).rolling(60, min_periods=45).mean()
    location = ((2 * bars.close - bars.high - bars.low) / (bars.high - bars.low)).fillna(0)
    volume = bars.volume.where(bars.volume.ge(0))
    v3 = volume.rolling(3).sum()
    typical = volume.shift(3).rolling(60, min_periods=45).median()
    pressure = (location * volume).rolling(3).sum() / v3.where(v3.gt(0))
    baseline = (location * volume).rolling(15).sum() / volume.rolling(15).sum().replace(0, np.nan)
    at = frame.decision_ms - MINUTE
    frame["vol_ratio_5_60"] = (
        np.sqrt(recent / slow.replace(0, np.nan)).clip(0, 5).reindex(at).to_numpy()
    )
    frame["jump_concentration"] = (
        (r.pow(2).rolling(5).max() / (recent * 5).replace(0, np.nan)).reindex(at).to_numpy()
    )
    frame["volume_surprise"] = (
        np.log1p(v3 / (3 * typical).replace(0, np.nan)).clip(0, 6).reindex(at).to_numpy()
    )
    frame["volume_pressure"] = pressure.reindex(at).to_numpy()
    frame["volume_pressure_change"] = (pressure - baseline).reindex(at).to_numpy()
    for horizon, states in frame.groupby("minutes_left"):
        n = 15 - horizon
        clocks = states.open_ms.to_numpy()[:, None] + np.arange(n) * MINUTE
        selected = bars.reindex(clocks.ravel())
        c = np.log(selected.close.to_numpy().reshape(-1, n))
        high = np.log(selected.high.to_numpy().reshape(-1, n)).max(axis=1)
        low = np.log(selected.low.to_numpy().reshape(-1, n)).min(axis=1)
        anchor_bar = bars.reindex(states.open_ms - MINUTE)
        anchor = np.log((anchor_bar.open.to_numpy() + anchor_bar.close.to_numpy()) / 2)
        path = c - anchor[:, None]
        total = np.abs(np.diff(np.column_stack([np.zeros(len(c)), path]), axis=1)).sum(axis=1)
        width = high - low
        crossing = (path[:, 1:] * path[:, :-1] < 0).mean(axis=1)
        ready = np.isfinite(path).all(axis=1)
        path_values = {
            "path_efficiency": path[:, -1] / np.maximum(total, 1e-9),
            "path_occupancy": np.sign(path).mean(axis=1),
            "path_location": (2 * c[:, -1] - high - low) / np.maximum(width, 1e-9),
            "anchor_crossings": crossing,
            "range_vs_vol": width
            / np.maximum(np.sqrt(slow.reindex(states.decision_ms - MINUTE)), 1e-9)
            / np.sqrt(n),
        }
        for name, vals in path_values.items():
            frame.loc[states.index, name] = np.where(ready, vals, np.nan)
    if "last_ts" in bars:
        expired = at.to_numpy() + MINUTE - bars.last_ts.reindex(at).to_numpy() > MAX_SPOT_AGE
        frame.loc[expired, [*PATH, *VOL, *FLOW]] = np.nan
    return frame


def add_features(orders, bars):
    parts = []
    for asset, g in orders.groupby("asset"):
        asset_bars = bars.loc[bars.asset.eq(asset)]
        if asset_bars.empty:
            raise ValueError(f"Missing Coinbase bars for {asset}")
        part = expand_features(g, asset_bars)
        part[SIGNED] = part[SIGNED].mul(part.side, axis=0)
        parts.append(part)
    return pd.concat(parts).sort_index(kind="stable").reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--pi-bars", type=Path, default=PI / "parquet_own_asset" / "coinbase_bars.parquet"
    )
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a new output directory")
    historical = add_features(decisions(history_panel(ROOTS, HORIZONS)), minute_bars(ROOTS))
    nov = add_features(decisions(history_panel([NOVEMBER], HORIZONS)), minute_bars([NOVEMBER]))
    laptop = add_features(decisions(tick_inputs(LAPTOP, LAPTOP, HORIZONS)), laptop_bars(LAPTOP))
    pi_tape = pi_bars(PI, args.pi_bars)
    pi = add_features(
        decisions(tick_inputs(PI / "parquet_hourly", PI / "parquet_shock", HORIZONS)), pi_tape
    )
    venues = [
        ("nov_09_15_displayed", nov, "displayed", None),
        ("nov_09_15_next_minute", nov, "next_minute", None),
        ("laptop", laptop, "100ms", LAPTOP),
        ("pi", pi, "100ms", PI / "parquet_shock"),
    ]
    with threadpool_limits(limits=3):
        validation, summary, trades, scores = split_study(
            historical, venues, quoted=True, families=FAMILIES
        )
    args.output.mkdir(parents=True)
    validation.to_csv(args.output / "validation.csv", index=False)
    summary.to_csv(args.output / "summary.csv", index=False)
    scores.to_csv(args.output / "forecast_scores.csv", index=False)
    trades.to_parquet(args.output / "decisions.parquet", index=False)
    (
        trades.dropna(subset=["pnl_at_limit"])
        .groupby(["family", "period", "confidence_band"])
        .pnl_at_limit.agg(["size", "mean", "sum"])
        .to_csv(args.output / "confidence.csv")
    )
    coverage = []
    for period, rows in [
        ("history", historical),
        ("november", nov),
        ("laptop", laptop),
        ("pi", pi),
    ]:
        for family, fields in FAMILIES.items():
            complete = ~rows[fields].isna().any(axis=1)
            coverage.append(
                {
                    "period": period,
                    "family": family,
                    "actions": len(rows),
                    "complete_actions": complete.sum(),
                }
            )
    pd.DataFrame(coverage).to_csv(args.output / "coverage.csv", index=False)
    print(
        summary.loc[
            summary.period.str.startswith("nov") | summary.period.isin(["laptop", "pi"]),
            [
                "family",
                "period",
                "passes_validation",
                "fills",
                "pnl_at_limit",
                "pnl_at_observed_ask",
                "equal_cash_sized_pnl",
            ],
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
