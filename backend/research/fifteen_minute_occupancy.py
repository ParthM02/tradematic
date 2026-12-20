"""Replay entries based on time spent above or below the 50-cent YES midpoint.

    uv run python -m backend.research.fifteen_minute_occupancy \\
        --snapshot SNAPSHOT_DIR --output OUTPUT_DIR
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .settlement_replay import (
    FEE,
    MAX_BOOK_AGE,
    MAX_SPREAD,
    MINUTE,
    TICK_DELAY,
    attach_quotes,
    checkpoints,
    quote_columns,
)

MINUTES = (10, 11, 12, 13)
THRESHOLDS = (0.60, 0.70, 0.75, 0.80, 0.90)
MIN_COVERAGE = 0.80
EPS = 1e-9
QUOTE_COLUMNS = ["symbol", "recv", "yes_bid", "no_bid", "yes_bid_sz", "no_bid_sz"]


def occupancy(rows, book):
    """Integrate fresh quote intervals up to each decision on the receive clock."""
    clock = book.clock_ms.to_numpy()
    end = np.minimum(np.r_[clock[1:], clock[-1] + MAX_BOOK_AGE], clock + MAX_BOOK_AGE)
    start = np.maximum(clock, max(rows.open_ms.iloc[0], rows.known_ms.iloc[0]))
    durations = np.maximum(np.minimum(rows.decision_ms.to_numpy()[:, None], end) - start, 0)
    midpoint = (book.yes_bid + book.yes_ask).to_numpy() / 2
    quoted = durations[:, np.isfinite(midpoint)].sum(axis=1)
    yes = durations[:, midpoint > 0.5 + EPS].sum(axis=1)
    no = durations[:, midpoint < 0.5 - EPS].sum(axis=1)
    return rows.assign(
        coverage=quoted / (rows.decision_ms - rows.open_ms),
        yes_fraction=yes / np.where(quoted > 0, quoted, np.nan),
        no_fraction=no / np.where(quoted > 0, quoted, np.nan),
    )


def panel(snapshot):
    directory = snapshot / "parquet"
    markets = pd.read_parquet(directory / "markets.parquet")
    markets = markets.sort_values("recv", kind="stable").drop_duplicates("ticker")
    rows = checkpoints(markets.rename(columns={"recv": "known_ms"}), [15 - m for m in MINUTES])
    rows = rows.loc[rows.known_ms.lt(rows.decision_ms)].copy()
    rows["minute"] = 15 - rows.minutes_left
    rows["day"] = pd.to_datetime(rows.open_ms, unit="ms", utc=True).dt.normalize()
    outcomes = pd.read_parquet(directory / "settlements.parquet", columns=["ticker", "result"])
    outcomes = outcomes.loc[outcomes.result.isin(["yes", "no"])].drop_duplicates()
    rows = rows.merge(outcomes, on="ticker", how="left", validate="many_to_one")
    parts = []
    for _, day in rows.groupby("day"):
        quotes = pd.read_parquet(
            directory / "wb_quote.parquet",
            columns=QUOTE_COLUMNS,
            filters=[
                ("recv", ">=", int(day.open_ms.min()) - MAX_BOOK_AGE),
                ("recv", "<", int(day.decision_ms.max()) + TICK_DELAY),
                ("symbol", "in", day.ticker.unique().tolist()),
            ],
        ).rename(columns={"symbol": "ticker", "recv": "clock_ms"})
        quotes = quote_columns(
            quotes.assign(
                yes_ask=1 - quotes.no_bid,
                yes_ask_size=quotes.no_bid_sz,
                no_ask_size=quotes.yes_bid_sz,
            )
        ).sort_values("clock_ms", kind="stable")
        phase = quotes.clock_ms % MINUTE
        state = attach_quotes(
            day,
            quotes.loc[phase.ge(MINUTE - MAX_BOOK_AGE) | phase.lt(TICK_DELAY)],
            TICK_DELAY,
            recorded=True,
        )
        by_ticker = dict(tuple(quotes.groupby("ticker", sort=False)))
        for ticker, group in state.groupby("ticker", sort=False):
            book = by_ticker.get(ticker)
            if book is None:
                parts.append(group.assign(coverage=0.0, yes_fraction=np.nan, no_fraction=np.nan))
            else:
                parts.append(occupancy(group, book))
    return pd.concat(parts, ignore_index=True).sort_values(["decision_ms", "ticker"])


def first_signals(states, threshold):
    qualified = states.yes_fraction.ge(threshold - EPS) | states.no_fraction.ge(threshold - EPS)
    signals = states.loc[qualified].drop_duplicates("ticker").copy()
    return signals.assign(
        buy_yes=signals.yes_fraction.ge(threshold - EPS),
        favorite_yes=signals.midpoint.gt(0.5 + EPS).where(signals.midpoint.sub(0.5).abs().gt(EPS)),
    )


def execute(signals, side):
    orders = signals.loc[signals[side].notna()].copy()
    buy_yes = orders[side].astype(bool)
    orders["limit"] = np.where(buy_yes, orders.yes_ask, orders.no_ask)
    ask = np.where(buy_yes, orders.yes_ask_delayed, orders.no_ask_delayed)
    depth = np.where(buy_yes, orders.yes_ask_size_delayed, orders.no_ask_size_delayed)
    orders["fill_price"] = np.where((ask <= orders.limit + EPS) & (depth >= 1), ask, np.nan)
    orders["win"] = buy_yes.eq(orders.result.eq("yes")).where(orders.result.notna())
    orders["cost"] = orders.fill_price + FEE
    orders["net_pnl"] = orders.win.astype(float) - orders.cost
    return orders


def summarize(orders):
    settled = orders.loc[orders.net_pnl.notna()]
    cost = settled.cost.sum()
    net = settled.net_pnl.sum()
    return {
        "signals": len(orders),
        "accuracy": orders.win.mean(),
        "fills": orders.fill_price.notna().sum(),
        "settled_fills": len(settled),
        "fill_accuracy": settled.win.mean(),
        "avg_cost": settled.cost.mean(),
        "cost": cost,
        "net_pnl": net,
        "return_on_cost": net / cost if cost else np.nan,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")

    states = panel(args.snapshot)
    usable = states.loc[states.coverage.ge(MIN_COVERAGE - EPS) & states.midpoint.notna()]
    usable = usable.loc[usable.spread.le(MAX_SPREAD + EPS)]
    summaries, details = [], []
    for threshold in THRESHOLDS:
        for timing in ("first", *MINUTES):
            sample = usable if timing == "first" else usable.loc[usable.minute.eq(timing)]
            signals = first_signals(sample, threshold)
            for side in ("buy_yes", "favorite_yes"):
                orders = execute(signals, side).assign(
                    threshold=threshold, timing=timing, rule=side
                )
                summaries.append(
                    {"threshold": threshold, "timing": timing, "rule": side, **summarize(orders)}
                )
                details.append(orders)

    args.output.mkdir(parents=True)
    states.to_parquet(args.output / "checkpoints.parquet", index=False)
    pd.concat(details, ignore_index=True).assign(
        timing=lambda frame: frame.timing.astype(str)
    ).to_parquet(args.output / "orders.parquet", index=False)
    results = pd.DataFrame(summaries)
    results.to_csv(args.output / "summary.csv", index=False)
    print(results.loc[results.timing.eq("first")].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
