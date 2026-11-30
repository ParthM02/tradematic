"""Estimate one settlement distribution per hourly crypto ladder and replay entries."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit, stdtr
from scipy.stats import t
from sklearn.isotonic import IsotonicRegression

from .kalshi_overlay import pnl_interval
from .settlement_replay import (
    ASSETS,
    FEE,
    MAX_SPOT_AGE,
    MAX_SPREAD,
    MIN_EDGE,
    MINUTE,
    TICK_DELAY,
    attach_quotes,
    attach_recorded_books,
    attach_recorded_results,
    quote_columns,
    tick_bars,
    utc_ms,
)

HOUR = 60 * MINUTE
CHECKPOINTS = (30, 15, 5)
EXPIRY = ["asset", "close_ms"]
STATE = [*EXPIRY, "minutes_left"]
MARKET_COLUMNS = ["ticker", "open_time", "close_time", "strike_type", "floor_strike"]
POLICIES = ("market_curve", "spot_distribution", "hybrid")


def hourly_markets(frame):
    asset = frame.ticker.str.extract(r"^KX(BTC|ETH|SOL)D-")[0]
    rows = frame.loc[asset.notna() & frame.strike_type.eq("greater")].copy()
    rows["asset"] = asset
    rows["open_ms"], rows["close_ms"] = utc_ms(rows.open_time), utc_ms(rows.close_time)
    rows["strike"] = pd.to_numeric(rows.floor_strike, errors="coerce")
    return rows.loc[
        rows.close_ms.sub(rows.open_ms).eq(HOUR) & rows.close_ms.mod(HOUR).eq(0) & rows.strike.gt(0)
    ].drop(columns=["open_time", "close_time", "strike_type", "floor_strike"])


def spot_states(markets, bars):
    states = (
        markets[EXPIRY]
        .drop_duplicates()
        .merge(
            pd.DataFrame({"minutes_left": CHECKPOINTS}),
            how="cross",
        )
    )
    states["decision_ms"] = states.close_ms - states.minutes_left * MINUTE
    if bars.empty:
        return states.assign(spot=np.nan, price_scale=np.nan)
    bars = bars.reindex(range(bars.index.min(), bars.index.max() + MINUTE, MINUTE))
    squared_returns = np.log(bars.close).diff().pow(2)
    recent = squared_returns.rolling(15, min_periods=12).mean()
    slow = squared_returns.rolling(60, min_periods=45).mean()
    rms = np.sqrt((recent + slow) / 2).clip(lower=1e-6)
    at = states.decision_ms - MINUTE
    last_bar = bars.reindex(at)
    states["spot"] = last_bar.close.to_numpy()
    if "last_ts" in bars:
        expired = states.decision_ms.to_numpy() - last_bar.last_ts.to_numpy() > MAX_SPOT_AGE
        states.loc[expired, "spot"] = np.nan
    # Independent price increments before the last minute contribute their
    # full variance. Averaging that final minute contributes 1/3 of a step.
    states["price_scale"] = rms.reindex(at).to_numpy() * np.sqrt(states.minutes_left - 2 / 3)
    return states


def settlement_targets(markets):
    resolved = markets.loc[markets.expiration_value.gt(0), [*EXPIRY, "expiration_value"]]
    if resolved.groupby(EXPIRY).expiration_value.nunique().gt(1).any():
        raise ValueError("Contracts in the same hourly ladder have different expiration values")
    return resolved.drop_duplicates(EXPIRY)


def historical_quotes(path, calibration_ms):
    offsets = [(60 - k + lag) * MINUTE for k in CHECKPOINTS for lag in (0, 1)]
    parts = []
    for frame in pd.read_csv(
        path,
        usecols=["ticker", "end_ts", "yes_bid", "yes_ask"],
        chunksize=400_000,
    ):
        clock = frame.end_ts * 1_000
        keep = clock.ge(calibration_ms) & clock.mod(HOUR).isin(offsets)
        parts.append(frame.loc[keep].assign(clock_ms=clock.loc[keep]))
    return quote_columns(
        pd.concat(parts, ignore_index=True).drop_duplicates(["ticker", "clock_ms"])
    )


def historical_panels(root, calibration_ms):
    samples, snapshots = [], []
    for asset in ASSETS:
        markets = hourly_markets(
            pd.read_csv(
                root / "kalshi" / f"markets_hourly_{asset}USD.csv",
                usecols=[*MARKET_COLUMNS, "expiration_value", "result"],
            )
        )
        bars = pd.read_csv(
            root / "coinbase" / f"{asset.lower()}usd_m1_bars_coinbase.csv",
            usecols=["dt", "close"],
        )
        bars["start_ms"] = utc_ms(bars.dt)
        bars = bars.loc[bars.close.gt(0)].drop_duplicates("start_ms").set_index("start_ms")
        states = spot_states(markets, bars)
        samples.append(states.merge(settlement_targets(markets), on=EXPIRY, validate="many_to_one"))

        quotes = historical_quotes(
            root / "kalshi" / f"candles_hourly_{asset}USD.csv", calibration_ms
        )
        clocks = [(60 - k) * MINUTE for k in CHECKPOINTS]
        entries = quotes.loc[quotes.clock_ms.mod(HOUR).isin(clocks), ["ticker", "clock_ms"]]
        rows = entries.rename(columns={"clock_ms": "decision_ms"}).merge(
            markets[["ticker", *EXPIRY, "strike", "result"]],
            on="ticker",
            validate="many_to_one",
        )
        rows = rows.merge(states, on=[*EXPIRY, "decision_ms"], validate="many_to_one")
        snapshots.append(attach_quotes(rows, quotes, MINUTE, recorded=False))
    return pd.concat(samples, ignore_index=True), pd.concat(snapshots, ignore_index=True)


def recorded_panel(directory):
    metadata = pd.read_parquet(
        directory / "markets.parquet", columns=[*MARKET_COLUMNS, "recv", "type"]
    )
    markets = hourly_markets(metadata.loc[metadata.type.eq("market")])
    markets = markets.sort_values("recv", kind="stable").drop_duplicates("ticker")
    markets = markets.rename(columns={"recv": "known_ms"}).drop(columns="type")
    if markets.empty:
        raise ValueError(f"No hourly above-strike markets in {directory}")
    tape = pd.read_parquet(
        directory / "cb_ticker.parquet",
        columns=["product", "ts", "recv", "price"],
    )
    states = pd.concat(
        [
            spot_states(group, tick_bars(tape.loc[tape["product"].eq(f"{asset}-USD")]))
            for asset, group in markets.groupby("asset")
        ],
        ignore_index=True,
    )
    rows = markets.merge(states, on=EXPIRY)
    rows = rows.loc[rows.decision_ms.gt(rows.known_ms)]
    quotes = attach_recorded_books(rows, directory)
    return attach_recorded_results(quotes, directory)


def fit_distributions(samples):
    fitted = {}
    for key, group in samples.dropna(subset=["spot", "price_scale"]).groupby(
        ["asset", "minutes_left"]
    ):
        residual = np.log(group.expiration_value / group.spot) / group.price_scale
        fitted[key] = t.fit(residual)
    return fitted


def frozen_spot_densities(config):
    expected = {
        "entry_fee": FEE,
        "maximum_spread": MAX_SPREAD,
        "minimum_edge": MIN_EDGE,
        "checkpoints_minutes_left": list(CHECKPOINTS),
    }
    if any(config[key] != value for key, value in expected.items()):
        raise ValueError("Frozen execution settings differ from the hourly replay")
    return {
        (asset, k): config["models"][f"{asset}_{k}m"]["density"]
        for asset in ASSETS
        for k in CHECKPOINTS
    }


def quote_curves(rows, distributions):
    rows = rows.dropna(subset=["midpoint", "spot", "price_scale"]).copy()
    rows[["spot_distribution", "isotonic_midpoint"]] = np.nan
    for keys, group in rows.groupby(["asset", "minutes_left"]):
        df, loc, scale = distributions[keys]
        strike_distance = np.log(group.spot / group.strike) / group.price_scale
        rows.loc[group.index, "spot_distribution"] = stdtr(df, (strike_distance + loc) / scale)
    for _, group in rows.groupby(STATE):
        curve = IsotonicRegression(increasing=False).fit_transform(group.strike, group.midpoint)
        rows.loc[group.index, "isotonic_midpoint"] = curve
    return rows


def fit_quote_adjustment(frame):
    # Fit within each horizon/asset. Each expiry receives one unit of
    # weight regardless of the number of quoted strikes in its ladder.
    x = logit(frame.isotonic_midpoint.clip(0.005, 0.995)).to_numpy()
    y = frame.result.eq("yes").to_numpy(dtype=float)
    weight = (1 / frame.groupby(EXPIRY).ticker.transform("size")).to_numpy()
    weight /= weight.sum()

    def loss(params):
        odds = params[0] + params[1] * x
        return np.dot(weight, np.logaddexp(0, odds) - y * odds)

    fit = minimize(loss, [0, 1], bounds=[(-0.5, 0.5), (0.25, 4)])
    if not fit.success:
        raise ValueError(fit.message)
    intercept, slope = fit.x
    market = expit(intercept + slope * x)
    spot = frame.spot_distribution.to_numpy()

    def pooled_loss(alpha):
        p = np.clip((1 - alpha) * market + alpha * spot, 1e-9, 1 - 1e-9)
        return -np.dot(weight, y * np.log(p) + (1 - y) * np.log1p(-p))

    interior = minimize_scalar(pooled_loss, bounds=(0, 1), method="bounded").x
    alpha = min((0.0, interior, 1.0), key=pooled_loss)
    return intercept, slope, alpha


def add_forecasts(rows, distributions, adjustments):
    rows = quote_curves(rows, distributions)
    rows[["market_curve", "hybrid"]] = np.nan
    for keys, group in rows.groupby(["asset", "minutes_left"]):
        intercept, slope, alpha = adjustments[keys]
        q = expit(intercept + slope * logit(group.isotonic_midpoint.clip(0.005, 0.995)))
        rows.loc[group.index, "market_curve"] = q
        rows.loc[group.index, "hybrid"] = (1 - alpha) * q + alpha * group.spot_distribution
    return rows


def select_entries(rows, policy):
    yes = rows[policy] - rows.yes_ask - FEE
    no = 1 - rows[policy] - rows.no_ask - FEE
    edge = np.maximum(yes, no)
    entries = rows.loc[
        edge.ge(MIN_EDGE - 1e-9)
        & rows.spread.le(MAX_SPREAD + 1e-9)
        & rows.midpoint.between(0.10, 0.90)
    ].copy()
    entries["edge"] = edge.loc[entries.index]
    entries["buy_yes"] = yes.loc[entries.index].ge(no.loc[entries.index])
    entries["limit"] = np.where(entries.buy_yes, entries.yes_ask, entries.no_ask)
    return entries.sort_values(
        ["decision_ms", "edge", "ticker"],
        ascending=[True, False, True],
    ).drop_duplicates(EXPIRY)


def simulate(entries, *, delayed, recorded):
    entries = entries.copy()
    suffix = "_delayed" if delayed else ""
    ask = np.where(entries.buy_yes, entries["yes_ask" + suffix], entries["no_ask" + suffix])
    has_size = np.ones(len(entries), dtype=bool)
    if recorded:
        size = np.where(
            entries.buy_yes,
            entries["yes_ask_size" + suffix],
            entries["no_ask_size" + suffix],
        )
        has_size = size >= 1
    entries["fill"] = has_size & (ask <= entries.limit + 1e-9)
    entries["fill_price"] = np.where(entries.fill, ask, np.nan)
    outcome = entries.result.map({"yes": 1.0, "no": 0.0})
    entries["payout"] = np.where(entries.buy_yes, outcome, 1 - outcome)
    entries["net_pnl"] = entries.payout - entries.fill_price - FEE
    return entries


def forecast_table(rows, source):
    settled = rows.loc[rows.result.isin(["yes", "no"])]
    segments = [
        ("all", settled),
        ("midpoint_35_to_65", settled.loc[settled.midpoint.between(0.35, 0.65)]),
        *settled.groupby("asset"),
    ]
    for label, group in segments:
        y = group.result.eq("yes")
        for policy in ("midpoint", *POLICIES):
            p = group[policy]
            ties = np.isclose(p, 0.5, rtol=0, atol=1e-9)
            scores = (
                group[EXPIRY]
                .assign(
                    brier=(p - y).pow(2),
                    correct=p.gt(0.5).eq(y).astype(float).where(~ties, 0.5),
                )
                .groupby(EXPIRY)
                .mean()
            )
            yield {
                "source": source,
                "segment": label,
                "policy": policy,
                "expiries": len(scores),
                "quotes": len(group),
                "brier": scores.brier.mean(),
                "direction_accuracy": scores.correct.mean(),
            }


def pnl_table(entries, recorded):
    settled = entries.dropna(subset=["net_pnl"])
    low, high = (np.nan, np.nan)
    if not recorded and len(settled):
        low, high = pnl_interval(
            settled.assign(
                window_id=pd.to_datetime(settled.close_ms, unit="ms", utc=True),
                scored_trade=True,
            )
        )
    same_book = None
    if recorded:
        same_book = (entries.fill & entries.book_recv_ms.eq(entries.book_recv_ms_delayed)).sum()
    return {
        "signals": len(entries),
        "fills": entries.fill.sum(),
        "settled_fills": len(settled),
        "fills_reusing_signal_book": same_book,
        "net_pnl": settled.net_pnl.sum(),
        "pnl_per_fill": settled.net_pnl.mean(),
        "lower_95": low,
        "upper_95": high,
        "mean_predicted_edge_at_signal": settled.edge.mean(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--history", type=Path, required=True, help="root of Coinbase and Kalshi CSVs"
    )
    parser.add_argument(
        "--recording",
        type=Path,
        action="append",
        default=[],
        help="recorder Parquet directory or its parent; repeat for each capture",
    )
    parser.add_argument("--calibration-start", default="2026-07-10")
    parser.add_argument("--test-start", default="2026-07-24")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    calibration_ms = pd.Timestamp(args.calibration_start, tz="UTC").value // 1_000_000
    test_ms = pd.Timestamp(args.test_start, tz="UTC").value // 1_000_000
    if args.output.exists() or calibration_ms >= test_ms:
        parser.error("use a new output directory and a calibration start before the test start")

    samples, candles = historical_panels(args.history, calibration_ms)
    training = samples.loc[samples.close_ms.lt(calibration_ms)]
    distributions = fit_distributions(training)
    expected_models = {(asset, minutes) for asset in ASSETS for minutes in CHECKPOINTS}
    if distributions.keys() != expected_models:
        parser.error("the split needs numeric training settlements for each asset and checkpoint")
    fit_quotes = candles.loc[candles.decision_ms.ge(calibration_ms) & candles.close_ms.lt(test_ms)]
    fit_quotes = fit_quotes.loc[fit_quotes.result.isin(["yes", "no"])]
    calibration = quote_curves(fit_quotes, distributions)
    adjustments = {
        keys: fit_quote_adjustment(group)
        for keys, group in calibration.groupby(["asset", "minutes_left"])
    }
    if adjustments.keys() != expected_models:
        parser.error("the split needs calibration quotes for each asset and checkpoint")
    candles = candles.loc[candles.decision_ms.ge(test_ms)]
    sources = [("historical", candles, False)]
    for path in args.recording:
        directory = path / "parquet" if (path / "parquet").is_dir() else path
        name = directory.parent.name if directory.name.startswith("parquet") else directory.name
        if any(source == name for source, _, _ in sources):
            parser.error(f"duplicate source {name}")
        sources.append((name, recorded_panel(directory), True))

    forecasts, metrics, trades = [], [], []
    for source, rows, recorded in sources:
        rows = add_forecasts(rows, distributions, adjustments)
        forecasts.extend(forecast_table(rows, source))
        for policy in POLICIES:
            entries = select_entries(rows, policy)
            scenarios = (
                (("100ms_limit", True),)
                if recorded
                else (
                    ("displayed", False),
                    ("next_minute_limit", True),
                )
            )
            for scenario, delayed in scenarios:
                simulated = simulate(entries, delayed=delayed, recorded=recorded)
                trades.append(simulated.assign(source=source, scenario=scenario, policy=policy))
                metrics.append(
                    {
                        "source": source,
                        "scenario": scenario,
                        "policy": policy,
                        "expiries_with_quotes_and_spot": len(rows[EXPIRY].drop_duplicates()),
                        **pnl_table(simulated, recorded),
                    }
                )

    args.output.mkdir(parents=True)
    pd.DataFrame(forecasts).to_csv(args.output / "forecasts.csv", index=False)
    result = pd.DataFrame(metrics)
    result.to_csv(args.output / "results.csv", index=False)
    pd.concat(trades, ignore_index=True).to_parquet(args.output / "decisions.parquet", index=False)
    config = {
        "historical_input": str(args.history),
        "recording_inputs": [str(path) for path in args.recording],
        "calibration_start": args.calibration_start,
        "test_start": args.test_start,
        "checkpoints_minutes_left": CHECKPOINTS,
        "entry_fee": FEE,
        "minimum_edge": MIN_EDGE,
        "maximum_spread": MAX_SPREAD,
        "tick_delay_ms": TICK_DELAY,
        "models": {
            f"{asset}_{minutes}m": {
                "density": distributions[asset, minutes],
                "market_adjustment": adjustments[asset, minutes],
                "train_expiries": len(
                    training.loc[
                        training.asset.eq(asset) & training.minutes_left.eq(minutes)
                    ].dropna(subset=["spot", "price_scale"])
                ),
                "calibration_expiries": calibration.loc[
                    calibration.asset.eq(asset) & calibration.minutes_left.eq(minutes), "close_ms"
                ].nunique(),
            }
            for asset, minutes in adjustments
        },
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(
        result[["source", "scenario", "policy", "settled_fills", "net_pnl", "pnl_per_fill"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
