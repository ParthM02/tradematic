"""Fit a 15-minute Kalshi settlement model and replay one-contract entries offline."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from .kalshi_overlay import pnl_interval

ASSETS = ("BTC", "ETH", "SOL")
CHECKPOINTS = (10, 5, 2)  # minutes remaining
MINUTE = 60_000
FEE = 0.02
MIN_EDGE = 0.02
MAX_SPREAD = 0.05
MAX_BOOK_AGE = 2_000
MAX_SPOT_AGE = 10_000
TICK_DELAY = 100
FEATURES = {
    "spot_only": ["spot_z"],
    "book_only": ["book_logit"],
    "spot_and_book": ["book_logit", "spot_z"],
}


def utc_ms(values):
    return pd.to_datetime(values, format="ISO8601", utc=True).astype("int64") // 1_000_000


def market_windows(markets):
    markets = markets.copy()
    markets["asset"] = markets.ticker.str.extract(r"^KX(BTC|ETH|SOL)15M-")[0]
    markets = markets.dropna(subset=["asset"])
    markets["open_ms"] = utc_ms(markets.open_time)
    markets["close_ms"] = utc_ms(markets.close_time)
    markets = markets.loc[
        (markets.close_ms - markets.open_ms).eq(15 * MINUTE)
        & (markets.open_ms % (15 * MINUTE)).eq(0)
    ]
    return markets.drop(columns=["open_time", "close_time"])


def checkpoints(markets, minutes_left=CHECKPOINTS):
    rows = market_windows(markets).merge(pd.DataFrame({"minutes_left": minutes_left}), how="cross")
    rows["decision_ms"] = rows.close_ms - rows.minutes_left * MINUTE
    return rows


def tick_bars(ticks):
    """Start-stamped Coinbase trade bars as known by the end of each minute."""
    ticks = ticks.dropna(subset=["ts", "recv"]).copy()
    ticks["start_ms"] = ticks.ts.astype("int64") // MINUTE * MINUTE
    eligible = (
        ticks.recv.lt(ticks.start_ms + MINUTE)
        & ticks.recv.ge(ticks.ts)
        & np.isfinite(ticks.price)
        & ticks.price.gt(0)
    )
    ticks = ticks.loc[eligible].sort_values(["ts", "recv"], kind="stable")
    return ticks.groupby("start_ms").agg(
        open=("price", "first"), close=("price", "last"), last_ts=("ts", "last")
    )


def spot_feature(rows, bars):
    # Reindex before taking returns so missing minutes cannot become short returns.
    bars = bars.reindex(range(bars.index.min(), bars.index.max() + MINUTE, MINUTE))
    return_sq = np.log(bars.close).diff().pow(2)
    volatility = np.sqrt(return_sq.rolling(60, min_periods=45).mean()).clip(lower=1e-6)
    # Approximate the minute before contract open from Coinbase. The relative
    # move cancels a constant multiplicative Coinbase-to-index basis.
    anchor = ((bars.open + bars.close) / 2).reindex(rows.open_ms - MINUTE).to_numpy()
    prior = bars.reindex(rows.decision_ms - MINUTE)
    current = prior.close.to_numpy()
    if "last_ts" in prior:
        age = rows.decision_ms.to_numpy() - prior.last_ts.to_numpy()
        current = np.where(age <= MAX_SPOT_AGE, current, np.nan)
        anchor_age = rows.open_ms.to_numpy() - bars.last_ts.reindex(rows.open_ms - MINUTE)
        anchor = np.where(anchor_age.to_numpy() <= MAX_SPOT_AGE, anchor, np.nan)
    sigma = volatility.reindex(rows.decision_ms - MINUTE).to_numpy()
    # Under a random walk, averaging the final minute makes its variance 1/3
    # of a minute step. Earlier increments contribute their full variance.
    distance = np.log(current / anchor) / (sigma * np.sqrt(rows.minutes_left - 2 / 3))
    return distance.clip(-6, 6)


def quote_columns(quotes):
    valid = (
        quotes.yes_bid.between(0, 1, inclusive="neither")
        & quotes.yes_ask.between(0, 1, inclusive="neither")
        & quotes.yes_ask.ge(quotes.yes_bid - 1e-9)
    )
    quotes = quotes.copy()
    quotes["yes_ask"] = quotes.yes_ask.where(valid)
    quotes["no_ask"] = (1 - quotes.yes_bid).where(valid)
    return quotes


def attach_quotes(rows, quotes, delay_ms, *, recorded):
    columns = ["yes_ask", "no_ask"]
    if recorded:
        quotes = quotes.assign(book_recv_ms=quotes.clock_ms)
        columns.extend(["yes_ask_size", "no_ask_size", "book_recv_ms"])
    for delay, suffix in ((0, ""), (delay_ms, "_delayed")):
        left = rows[["ticker", "decision_ms"]].assign(clock_ms=rows.decision_ms + delay)
        if recorded:
            # Keep invalid/empty books in the stream. A new empty book
            # supersedes the previous two-sided quote.
            joined = pd.merge_asof(
                left.sort_values("clock_ms"),
                quotes[["ticker", "clock_ms", *columns]].sort_values("clock_ms", kind="stable"),
                on="clock_ms",
                by="ticker",
                tolerance=MAX_BOOK_AGE,
                direction="backward",
                allow_exact_matches=False,
            )
        else:
            joined = left.merge(
                quotes[["ticker", "clock_ms", *columns]],
                on=["ticker", "clock_ms"],
                how="left",
                validate="many_to_one",
            )
        keyed = joined.set_index(["ticker", "decision_ms"])
        keys = pd.MultiIndex.from_frame(rows[["ticker", "decision_ms"]])
        for column in columns:
            rows[column + suffix] = keyed[column].reindex(keys).to_numpy()
    rows["midpoint"] = (rows.yes_ask + 1 - rows.no_ask) / 2
    rows["book_logit"] = logit(rows.midpoint.clip(0.005, 0.995))
    rows["spread"] = rows.yes_ask + rows.no_ask - 1
    return rows


def history_panel(roots, minutes_left=CHECKPOINTS):
    market_cols = ["ticker", "open_time", "close_time", "result"]
    quote_cols = ["ticker", "end_ts", "yes_bid", "yes_ask"]
    panels = []
    for asset in ASSETS:
        markets, quotes, spot = [], [], []
        for root in roots:
            market_path = root / "kalshi" / f"markets_{asset}USD.csv"
            if market_path.exists():
                markets.append(pd.read_csv(market_path, usecols=market_cols))
                quotes.append(
                    pd.read_csv(root / "kalshi" / f"candles_{asset}USD.csv", usecols=quote_cols)
                )
            spot_path = root / "coinbase" / f"{asset.lower()}usd_m1_bars_coinbase.csv"
            if spot_path.exists():
                spot.append(pd.read_csv(spot_path, usecols=["dt", "open", "close"]))
        if not markets or not spot:
            raise ValueError(f"Missing market or Coinbase files for {asset}")
        rows = checkpoints(pd.concat(markets).drop_duplicates("ticker"), minutes_left)
        q = pd.concat(quotes).drop_duplicates(["ticker", "end_ts"])
        q["clock_ms"] = q.end_ts * 1_000
        bars = pd.concat(spot)
        bars["start_ms"] = utc_ms(bars.dt)
        bars = bars.loc[bars.open.gt(0) & bars.close.gt(0)]
        bars = bars.drop_duplicates("start_ms").set_index("start_ms")
        rows["spot_z"] = spot_feature(rows, bars[["open", "close"]])
        panels.append(attach_quotes(rows, quote_columns(q), MINUTE, recorded=False))
    return pd.concat(panels, ignore_index=True)


def recorded_markets(directory):
    m = pd.read_parquet(
        directory / "markets.parquet", columns=["ticker", "open_time", "close_time", "recv", "type"]
    )
    m = m.loc[m.type.eq("market")].sort_values("recv", kind="stable")
    return m.drop_duplicates("ticker").rename(columns={"recv": "known_ms"}).drop(columns="type")


def attach_recorded_books(rows, directory):
    q = pd.read_parquet(
        directory / "wb_quote.parquet",
        columns=[
            "symbol",
            "recv",
            "yes_bid",
            "no_bid",
            "yes_bid_sz",
            "no_bid_sz",
        ],
    ).rename(columns={"symbol": "ticker", "recv": "clock_ms"})
    q = q.loc[q.ticker.isin(rows.ticker) & q.clock_ms.notna()].copy()
    q["clock_ms"] = q.clock_ms.astype("int64")
    q["yes_ask"] = 1 - q.no_bid
    q["yes_ask_size"], q["no_ask_size"] = q.no_bid_sz, q.yes_bid_sz
    rows = attach_quotes(rows, quote_columns(q), TICK_DELAY, recorded=True)
    rows.loc[rows.decision_ms.lt(rows.known_ms), ["book_logit", "midpoint"]] = np.nan
    return rows


def attach_recorded_results(rows, directory):
    settlements_path = directory / "settlements.parquet"
    if not settlements_path.exists():
        return rows.assign(result=None)
    outcomes = pd.read_parquet(settlements_path, columns=["ticker", "type", "result"])
    result = outcomes.loc[outcomes.type.eq("settlement") & outcomes.result.isin(["yes", "no"])]
    return rows.merge(
        result[["ticker", "result"]].drop_duplicates(),
        on="ticker",
        how="left",
        validate="many_to_one",
    )


def recording_panel(directory):
    rows = checkpoints(recorded_markets(directory))
    rows["spot_z"] = np.nan
    # Keep partial windows and contracts with no recorded result in the denominator.
    spot = pd.read_parquet(
        directory / "cb_ticker.parquet", columns=["product", "ts", "recv", "price"]
    )
    for asset, group in rows.groupby("asset"):
        bars = tick_bars(spot.loc[spot["product"].eq(f"{asset}-USD")])
        if not bars.empty:
            rows.loc[group.index, "spot_z"] = spot_feature(group, bars)
    return attach_recorded_results(attach_recorded_books(rows, directory), directory)


def fit_models(train):
    train = train.dropna(subset=["spot_z", "book_logit"])
    train = train.loc[train.result.isin(["yes", "no"])]
    return {
        (checkpoint, policy): LogisticRegression(fit_intercept=False).fit(
            group[features],
            group.result.eq("yes"),
        )
        for checkpoint, group in train.groupby("minutes_left")
        for policy, features in FEATURES.items()
    }


def score(rows, models):
    rows = rows.copy()
    for policy in FEATURES:
        rows[policy] = np.nan
    ready = rows.spot_z.notna() & rows.book_logit.notna()
    for checkpoint, group in rows.loc[ready].groupby("minutes_left"):
        for policy, features in FEATURES.items():
            rows.loc[group.index, policy] = models[checkpoint, policy].predict_proba(
                group[features],
            )[:, 1]
    return rows


def replay(rows, policy, *, delayed, recorded):
    yes_edge = rows[policy] - rows.yes_ask - FEE
    no_edge = 1 - rows[policy] - rows.no_ask - FEE
    edge = np.maximum(yes_edge, no_edge)
    entries = (
        rows.loc[edge.ge(MIN_EDGE - 1e-9) & rows.spread.le(MAX_SPREAD + 1e-9)]
        .sort_values("decision_ms")
        .drop_duplicates("ticker")
        .copy()
    )
    entries["policy"] = policy
    entries["buy_yes"] = yes_edge.loc[entries.index].ge(no_edge.loc[entries.index])
    entries["edge"] = edge.loc[entries.index]
    entries["limit"] = np.where(entries.buy_yes, entries.yes_ask, entries.no_ask)
    suffix = "_delayed" if delayed else ""
    ask = np.where(entries.buy_yes, entries["yes_ask" + suffix], entries["no_ask" + suffix])
    depth = (
        np.where(entries.buy_yes, entries["yes_ask_size" + suffix], entries["no_ask_size" + suffix])
        if recorded
        else np.inf
    )
    entries["available_ask"] = ask
    entries["available_depth"] = depth if recorded else np.nan
    entries["status"] = np.select(
        [np.isnan(ask), ask > entries.limit + 1e-9, ~(np.asarray(depth) >= 1)],
        ["missing_book", "above_limit", "insufficient_depth"],
        default="assumed_fill",
    )
    entries["fill_price"] = entries.available_ask.where(entries.status.eq("assumed_fill"))
    outcome = entries.result.map({"yes": 1.0, "no": 0.0})
    entries["payout"] = np.where(entries.buy_yes, outcome, 1 - outcome)
    entries["net_pnl"] = entries.payout - entries.fill_price - FEE
    return entries


def summarize(rows, source, entries, scenario):
    n = rows.ticker.nunique()
    trades = entries.loc[entries.ticker.isin(rows.ticker)]
    scored = trades.dropna(subset=["net_pnl"])
    lower, upper = np.nan, np.nan
    if source == "historical" and len(scored):
        lower, upper = pnl_interval(
            scored.assign(
                window_id=pd.to_datetime(scored.open_ms, unit="ms", utc=True),
                scored_trade=True,
            )
        )
    return {
        "contracts": n,
        "settled": rows.loc[rows.result.isin(["yes", "no"]), "ticker"].nunique(),
        "ready": rows.loc[rows.book_logit.notna() & rows.spot_z.notna(), "ticker"].nunique(),
        "signals": len(trades),
        "fills": trades.fill_price.notna().sum(),
        "fills_using_signal_book": (
            (trades.fill_price.notna() & trades.book_recv_ms.eq(trades.book_recv_ms_delayed)).sum()
            if source != "historical" and scenario == "delayed_limit"
            else None
        ),
        "scored": len(scored),
        "net_pnl": scored.net_pnl.sum(),
        "pnl_per_fill": scored.net_pnl.mean(),
        "gross_per_fill": scored.net_pnl.mean() + FEE,
        "win_rate": scored.payout.mean(),
        "lower_95": lower,
        "upper_95": upper,
        "scenario": scenario,
    }


def forecast_metrics(subset, source, segment, policies):
    matched = subset.dropna(subset=["midpoint", *policies])
    matched = matched.loc[matched.result.isin(["yes", "no"])]
    seconds_to_close = (matched.close_ms - matched.decision_ms) // 1_000
    checkpoints = [("all", matched), *matched.groupby(seconds_to_close)]
    for checkpoint, rows in checkpoints:
        yes = rows.result.eq("yes")
        for policy in ("midpoint", *policies):
            probability = rows[policy]
            tied = np.isclose(probability, 0.5, rtol=0, atol=1e-9)
            correct = probability.gt(0.5).eq(yes).astype(float)
            yield {
                "source": source,
                "segment": segment,
                "checkpoint": "all" if checkpoint == "all" else f"{checkpoint}s",
                "policy": policy,
                "observations": len(rows),
                "contracts": rows.ticker.nunique(),
                "direction_ties": tied.sum(),
                "direction_accuracy": correct.where(~tied, 0.5).mean(),
                "brier": (probability - yes).pow(2).mean(),
            }


def evaluate(rows, source, policies=tuple(FEATURES)):
    time_et = pd.to_datetime(rows.open_ms, unit="ms", utc=True).dt.tz_convert("America/New_York")
    rows = rows.assign(
        session=np.where(
            time_et.dt.dayofweek.lt(5) & time_et.dt.hour.between(8, 17),
            "weekday_8_to_18_et",
            "other",
        )
    )
    segments = [("all", rows), *rows.groupby("asset"), *rows.groupby("session")]
    recorded = source != "historical"
    decisions, metrics, forecasts = [], [], []
    for policy in policies:
        for scenario, delayed in [("displayed", False), ("delayed_limit", True)]:
            entries = replay(rows, policy, delayed=delayed, recorded=recorded)
            decisions.append(entries.assign(source=source, scenario=scenario))
            for label, subset in segments:
                metrics.append(
                    dict(
                        source=source,
                        segment=label,
                        policy=policy,
                        **summarize(subset, source, entries, scenario),
                    )
                )
    for label, subset in segments:
        forecasts.extend(forecast_metrics(subset, source, label, policies))
    return pd.concat(decisions, ignore_index=True), metrics, forecasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--history",
        type=Path,
        action="append",
        required=True,
        help="data root with coinbase/ and kalshi/ CSVs; repeat for later bars",
    )
    parser.add_argument(
        "--recording",
        type=Path,
        action="append",
        default=[],
        help="recorder Parquet directory or its parent; repeat for each capture",
    )
    parser.add_argument("--test-start", default="2026-07-01", help="UTC historical holdout start")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output already exists")
    history = history_panel(args.history)
    cutoff = pd.Timestamp(args.test_start, tz="UTC").value // 1_000_000
    train = history.loc[history.close_ms.lt(cutoff)]
    test = history.loc[history.open_ms.ge(cutoff)]
    models = fit_models(train)
    if len(models) != len(CHECKPOINTS) * len(FEATURES) or test.empty:
        parser.error("the historical split needs training and holdout data at all checkpoints")
    sources = [("historical", test)]
    for directory in args.recording:
        parquet = directory / "parquet" if (directory / "parquet").is_dir() else directory
        source = directory.name if directory.name != "parquet" else directory.parent.name
        if source in dict(sources):
            parser.error(f"duplicate source name {source}")
        sources.append((source, recording_panel(parquet)))
    decisions, results, forecasts = [], [], []
    for source, rows in sources:
        trades, metrics, probabilities = evaluate(score(rows, models), source)
        decisions.append(trades)
        results.extend(metrics)
        forecasts.extend(probabilities)
    args.output.mkdir(parents=True)
    metrics = pd.DataFrame(results)
    metrics.to_csv(args.output / "results.csv", index=False)
    pd.DataFrame(forecasts).to_csv(args.output / "forecasts.csv", index=False)
    pd.concat(decisions, ignore_index=True).to_parquet(
        args.output / "decisions.parquet", index=False
    )
    config = {
        "history": [str(path) for path in args.history],
        "recordings": [str(path) for path in args.recording],
        "test_start_utc": args.test_start,
        "training_contracts": train.dropna(subset=["spot_z", "book_logit"])
        .loc[lambda rows: rows.result.isin(["yes", "no"]), "ticker"]
        .nunique(),
        "checkpoints_minutes_left": CHECKPOINTS,
        "fee": FEE,
        "min_edge": MIN_EDGE,
        "max_spread": MAX_SPREAD,
        "max_book_age_ms": MAX_BOOK_AGE,
        "max_spot_age_ms": MAX_SPOT_AGE,
        "historical_delay_ms": MINUTE,
        "recording_delay_ms": TICK_DELAY,
        "model_coefficients": {
            f"{checkpoint}_{policy}": dict(zip(FEATURES[policy], m.coef_[0]))
            for (checkpoint, policy), m in models.items()
        },
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    columns = ["source", "policy", "scenario", "signals", "fills", "scored", "pnl_per_fill"]
    print(metrics.loc[metrics.segment.eq("all"), columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
