"""Replay taker entries on early ETH and SOL contract-book swings."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .settlement_replay import (
    FEE,
    TICK_DELAY,
    attach_recorded_results,
    market_windows,
    recorded_markets,
)
from .strike_pairs import load_books
from .subsecond_scalp import EPS, MAX_AGE, Book, Spot, taker_replay

ROOTS = {
    "laptop": Path("backend/data/recorder/parquet"),
    "pi": Path("backend/data/pi_kaggle_refresh_20261119/parquet_shock"),
}
SWING = 0.05
RULES = ("fade", "follow", "reversal")
EXITS = ((750, False), (5_000, False), (15_000, False), (15_000, True))
FIELDS = ["decision_ms", "side", "entry_ms", "entry", "exit_ms", "exit", "status"]


def opening_signals(market, book, spot=None):
    """First 5¢ excursion from the observed open, then first confirmed reversal."""
    # When received packets share a millisecond, use the last available snapshot.
    clock = book.recv + 1
    latest = np.r_[book.recv[1:] != book.recv[:-1], True]
    mid = (book.ask[0] + book.bid[0]) / 2
    spread = book.ask[0] - book.bid[0]
    viable = (
        latest
        & (clock > max(market.open_ms, market.known_ms))
        & (clock - book.ts <= MAX_AGE)
        & np.isfinite(mid)
        & (book.ts >= market.open_ms)
    )
    idx = np.flatnonzero(viable)
    if not len(idx) or clock[idx[0]] > market.open_ms + 60_000:
        return {}
    # Sample starts at the first known two-sided quote. Missing future coverage
    # cannot disqualify an order after it was sent.
    first = idx[0]
    within = idx[clock[idx] < clock[first] + 30_000]
    direction = 0
    extreme = mid[first]
    signals = {}
    for i in within[1:]:
        eligible = spread[i] <= SWING + EPS and 0.1 <= mid[i] <= 0.9
        dx = mid[i] - mid[first]
        if direction == 0:
            if not eligible or abs(dx) < SWING - EPS:
                continue
            direction = 1 if dx > 0 else -1
            side = 0 if direction > 0 else 1
            signals["follow"] = (clock[i], side, book.ask[side, i])
            signals["fade"] = (clock[i], 1 - side, book.ask[1 - side, i])
            if spot is not None:
                start, now = spot.price(np.array([clock[first], clock[i]]) - 1, max_age=500)
                move = 10_000 * np.log(now / start)
                if direction * move >= 1:
                    signals["follow_confirmed_by_spot"] = signals["follow"]
                if abs(move) <= 0.5:
                    signals["fade_flat_spot"] = signals["fade"]
            extreme = mid[i]
            continue
        if direction * (mid[i] - extreme) > 0:
            extreme = mid[i]
        if eligible and direction * (extreme - mid[i]) >= SWING - EPS:
            side = 1 if direction > 0 else 0
            signals["reversal"] = (clock[i], side, book.ask[side, i])
            break
    return signals


def run(directory, settings):
    m = market_windows(recorded_markets(directory))
    m = attach_recorded_results(m.loc[m.asset.isin(["ETH", "SOL"])], directory)
    quotes = load_books([directory], m.ticker)
    by_ticker = dict(tuple(quotes.groupby("ticker", sort=False)))
    ticks = pd.read_parquet(
        directory / "cb_ticker.parquet", columns=["product", "ts", "recv", "bid", "ask"]
    )
    spots = {name.split("-")[0]: Spot.from_frame(rows) for name, rows in ticks.groupby("product")}
    records = []
    for market in m.itertuples():
        q = by_ticker.get(market.ticker)
        if q is None:
            continue
        book = Book.from_frame(q)
        venue = book.venue()
        signals = opening_signals(market, book, spots.get(market.asset))
        for rule, duration, target in settings:
            if rule not in signals:
                continue
            signal = tuple(np.atleast_1d(v) for v in signals[rule])
            orders = taker_replay(
                market,
                venue,
                signal,
                duration,
                TICK_DELAY,
                observed=book if target else None,
            )
            for order in orders:
                records.append(
                    {
                        **dict(zip(FIELDS, order, strict=True)),
                        "rule": rule,
                        "hold_ms": duration,
                        "target_exit": target,
                        "ticker": market.ticker,
                        "asset": market.asset,
                        "result": market.result,
                        "open_ms": market.open_ms,
                        "limit": signals[rule][2],
                    }
                )
    d = pd.DataFrame(records)
    filled = d.entry.notna()
    closed = d.exit.notna()
    payout = np.where(d.side.eq(0), d.result.eq("yes"), d.result.eq("no")).astype(float)
    settlement = pd.Series(payout, index=d.index).where(d.result.isin(["yes", "no"]))
    d["gross"] = np.where(filled, np.where(closed, d.exit, settlement) - d.entry, 0)
    d["fee"] = FEE * (filled.astype(int) + closed.astype(int))
    d["net"] = d.gross - d.fee
    d["net_worst"] = d.net.fillna(-d.entry - d.fee)
    d["net_at_limit"] = d.net_worst - (d.limit - d.entry).where(filled, 0)
    return d


def summarize(rows):
    trades = rows.loc[rows.entry.notna()]
    n = len(trades)
    return {
        "attempts": len(rows),
        "fills": n,
        "closed": int(trades.exit.notna().sum()),
        "settlement_fallbacks": int(trades.status.eq("settlement").sum()),
        "net_wins": int(trades.net.gt(0).sum()),
        "gross": rows.gross.sum(),
        "fees": rows.fee.sum(),
        "net": rows.net_worst.sum(),
        "net_at_limit": rows.net_at_limit.sum(),
        "net_per_fill": rows.net_worst.sum() / n if n else np.nan,
        "extra_1c_each_leg": rows.net_at_limit.sum() - 0.01 * (n + trades.exit.notna().sum()),
    }


def tables(data, by):
    return pd.DataFrame(
        [{**dict(zip(by, keys, strict=True)), **summarize(g)} for keys, g in data.groupby(by)]
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a new output directory")
    grid = [(rule, duration, target) for rule in RULES for duration, target in EXITS]
    grid += [(rule, 15_000, True) for rule in ("follow_confirmed_by_spot", "fade_flat_spot")]
    keys = ["rule", "hold_ms", "target_exit"]
    first = run(ROOTS["laptop"], grid)
    training = tables(first, keys)
    supported = training.loc[training.rule.isin(RULES) & training.fills.ge(30)]
    if supported.empty:
        raise ValueError("Insufficient development fills")
    best = supported.sort_values(["net_per_fill", "net"], ascending=False).iloc[0]
    choice = [(best.rule, int(best.hold_ms), bool(best.target_exit))]
    test = run(ROOTS["pi"], grid)
    selected = test.loc[
        test.rule.eq(best.rule)
        & test.hold_ms.eq(best.hold_ms)
        & test.target_exit.eq(best.target_exit)
    ]
    validation = tables(test, keys)
    args.output.mkdir(parents=True)
    training.to_csv(args.output / "laptop.csv", index=False)
    validation.to_csv(args.output / "pi.csv", index=False)
    tables(selected, [*keys, "asset"]).to_csv(args.output / "pi_selected_by_asset.csv", index=False)
    pd.concat(
        [first.assign(source="laptop"), test.assign(source="pi")], ignore_index=True
    ).to_parquet(
        args.output / "orders.parquet",
        index=False,
    )
    protocol = {
        "selected": choice,
        "selected_positive_on_laptop": bool(best.net > 0),
        "latency_ms": TICK_DELAY,
        "fee_per_leg": FEE,
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(training.round(4).to_string(index=False))
    print(validation.round(4).to_string(index=False))
    print(protocol, tables(selected, [*keys, "asset"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
