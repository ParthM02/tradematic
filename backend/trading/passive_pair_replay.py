"""Test the 4-cent round-trip hurdle on recorded 15-minute Webull books and prints."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from backend.recorder.records import hour_files
from backend.research.strike_pairs import load_books
from backend.trading.data.tick_capture import MINUTE_MS, _read_prints, book_rows, capture_markets
from backend.trading.env.kalshi_15m_env import DOLLAR, FEE

CENT = DOLLAR // 100
SECOND = 1_000
MAX_AGE = 2_000
ENTRY_LIFETIME = 120 * SECOND
CHECKPOINTS = (2, 5, 10)
TARGETS = (5, 8)
SIDES = ("cheaper", "dearer")
LATENCY = 100


@dataclass(frozen=True)
class Fill:
    time: int
    recognized: int
    source: str


def first_fill(book, prints, side, buying, arrival, deadline, limit):
    if arrival >= deadline:
        return None
    i = book_rows(book, np.array([arrival]), "ts", MAX_AGE)[0]
    if i >= 0:
        price = book[side].iloc[i] if buying else 1 - book["no" if side == "yes" else "yes"].iloc[i]
        executable = price * DOLLAR <= limit + 1e-7 if buying else price * DOLLAR >= limit - 1e-7
        if executable:
            return Fill(arrival, arrival + LATENCY, "arrival_book")

    # Print times are second buckets. Require the whole bucket to be inside
    # the order's live interval and ignore equal-price prints with unknown queue.
    stamps = prints.ts.to_numpy()
    start = np.searchsorted(stamps, arrival, "left")
    stop = np.searchsorted(stamps, deadline - SECOND, "right")
    interval = prints.iloc[start:stop]
    ticks = interval.yes_ticks if side == "yes" else DOLLAR - interval.yes_ticks
    taker_side = ("no" if side == "yes" else "yes") if buying else side
    qualifies = ticks.lt(limit) if buying else ticks.gt(limit)
    hits = interval.loc[interval.taker.eq(taker_side) & qualifies]
    if hits.empty:
        return None
    tick = hits.iloc[0]
    end_of_bucket = int(tick.ts) + SECOND
    return Fill(end_of_bucket, max(end_of_bucket + LATENCY, int(tick.received_ms)), "trade_through")


def replay_market(market, book, prints, checkpoint, target, entry_side):
    decision = market.open_ms + checkpoint * MINUTE_MS
    idx = book_rows(book, np.array([decision]), "recv", MAX_AGE)[0]
    if idx < 0 or decision <= market.known_ms:
        return None
    quote = book.iloc[idx]
    if not np.isfinite([quote.yes, quote.no]).all():
        return None
    bids = np.array([quote.yes_bid, quote.no_bid])
    side_idx = int(bids.argmin() if entry_side == "cheaper" else bids.argmax())
    side = ("yes", "no")[side_idx]
    buy = int(np.floor(bids[side_idx] * 100 + 1e-8)) * CENT
    sell = buy + target * CENT
    if not 20 * CENT <= buy <= 80 * CENT:
        return None
    close = int(market.close_ms)
    cutoff = close - 5 * SECOND
    entered = first_fill(
        book, prints, side, True, decision + LATENCY, min(decision + ENTRY_LIFETIME, cutoff), buy
    )
    exited = None
    if entered is not None:
        exited = first_fill(book, prints, side, False, entered.recognized + LATENCY, cutoff, sell)
    outcome = int(market.outcome == (1 - side_idx))
    if entered is None:
        net, status, fees = 0, "unfilled", 0
    elif exited is None:
        net, status, fees = outcome * DOLLAR - buy - FEE, "settled_open", FEE
    else:
        net, status, fees = sell - buy - 2 * FEE, "completed", 2 * FEE
    return {
        "ticker": market.ticker,
        "asset": market.asset,
        "decision_ms": decision,
        "close_ms": close,
        "checkpoint_minute": checkpoint,
        "target_gross_cents": target,
        "entry_side": entry_side,
        "side": side,
        "buy_limit_ticks": buy,
        "sell_limit_ticks": sell,
        "binary_payout": outcome,
        "entry_fill_ms": entered.time if entered else None,
        "entry_ack_ms": entered.recognized if entered else None,
        "entry_evidence": entered.source if entered else None,
        "exit_fill_ms": exited.time if exited else None,
        "exit_evidence": exited.source if exited else None,
        "status": status,
        "net_ticks": net,
        "fees_ticks": fees,
    }


def load_prints(markets, path, *, raw, workers):
    if raw:
        paths = hour_files(path, "webull")
        if not paths:
            raise ValueError(f"No trade prints found in {path}")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            trades = pd.concat(pool.map(_read_prints, paths), ignore_index=True)
        trades["received_ms"] = trades.recv_ns // 1_000_000
        trades["published_ms"] = pd.to_numeric(trades.published_ms, errors="coerce").fillna(
            trades.ts
        )
    else:
        trades = pd.read_parquet(
            path / "wb_tick.parquet",
            columns=["symbol", "trade_id", "time", "ts", "recv", "yes_price", "side", "volume"],
            filters=[("symbol", "in", markets.ticker.tolist())],
        ).rename(
            columns={
                "symbol": "ticker",
                "ts": "published_ms",
                "time": "ts",
                "recv": "received_ms",
                "yes_price": "price",
                "side": "taker",
                "volume": "qty",
            }
        )
    valid = (
        trades.ticker.isin(markets.ticker)
        & trades.qty.ge(1)
        & trades.taker.isin(["yes", "no"])
        & trades.price.between(0, 1, inclusive="neither")
        & trades.ts.le(trades.published_ms)
        & trades.published_ms.le(trades.received_ms)
    )
    one_lot = trades.loc[
        valid, ["ticker", "trade_id", "ts", "received_ms", "price", "taker"]
    ].copy()
    one_lot["yes_ticks"] = np.rint(one_lot.price * DOLLAR).astype(int)
    one_lot = one_lot.sort_values(["ts", "received_ms"], kind="stable").drop_duplicates(
        ["ticker", "trade_id"]
    )
    return {t: g for t, g in one_lot.groupby("ticker", sort=False)}


def replay_capture(metadata, quote_dir, print_dir, *, raw, workers):
    rows = capture_markets(metadata)
    east = pd.to_datetime(rows.open_ms, unit="ms", utc=True).dt.tz_convert("America/New_York")
    rows = rows.loc[rows.outcome.notna() & (east.dt.weekday < 5) & east.dt.hour.between(8, 17)]
    quotes = load_books([quote_dir], rows.ticker)
    markets = rows.loc[rows.ticker.isin(quotes.ticker)]
    prints = load_prints(markets, print_dir, raw=raw, workers=workers)
    books = {ticker: g for ticker, g in quotes.groupby("ticker", sort=False)}
    asks = (quotes.yes + quotes.no).dropna()
    empty_prints = pd.DataFrame(columns=["ts", "received_ms", "yes_ticks", "taker"])
    orders = []
    for m in markets.itertuples():
        for settings in product(CHECKPOINTS, TARGETS, SIDES):
            row = replay_market(m, books[m.ticker], prints.get(m.ticker, empty_prints), *settings)
            if row is not None:
                orders.append(row)
    coverage = {
        "markets": len(markets),
        "markets_with_one_lot_prints": len(prints),
        "two_sided_quotes": len(asks),
        "min_combined_ask": float(asks.min()),
        "combined_ask_below_96c": int(asks.lt(0.96).sum()),
    }
    return pd.DataFrame(orders), coverage


def summarize(orders):
    rows = []
    groups = ["source", "checkpoint_minute", "target_gross_cents", "entry_side"]
    for settings, group in orders.groupby(groups, sort=True):
        completed = group.status.eq("completed")
        open_only = group.status.eq("settled_open")
        first_fills = completed.sum() + open_only.sum()
        rows.append(
            dict(zip(groups, settings, strict=True))
            | {
                "attempts": len(group),
                "first_fills": first_fills,
                "completed": completed.sum(),
                "unpaired": open_only.sum(),
                "completion_rate": completed.sum() / first_fills if first_fills else np.nan,
                "paired_net": group.loc[completed, "net_ticks"].sum() / DOLLAR,
                "unpaired_net": group.loc[open_only, "net_ticks"].sum() / DOLLAR,
                "fees": group.fees_ticks.sum() / DOLLAR,
                "net": group.net_ticks.sum() / DOLLAR,
                "net_per_attempt": group.net_ticks.mean() / DOLLAR,
            }
        )
    return pd.DataFrame(rows)


def run(args):
    home, home_coverage = replay_capture(
        args.laptop, args.laptop, args.laptop, raw=False, workers=args.workers
    )
    print("Laptop replay", home_coverage, flush=True)
    pi, pi_coverage = replay_capture(
        args.pi_metadata, args.pi_quotes, args.pi_raw, raw=True, workers=args.workers
    )
    print("Pi replay", pi_coverage, flush=True)
    if home.empty or pi.empty:
        raise ValueError("Both captures must have eligible recorded orders")
    orders = pd.concat([home.assign(source="laptop"), pi.assign(source="pi")], ignore_index=True)
    result = summarize(orders)
    chosen = (
        result.loc[result.source.eq("laptop")]
        .sort_values(["net_per_attempt", "attempts"], ascending=False, kind="stable")
        .iloc[0]
    )
    key = ["checkpoint_minute", "target_gross_cents", "entry_side"]
    selection = result.loc[result[key].eq(chosen[key], axis="columns").all(axis=1)]
    args.output.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output / "summary.csv", index=False)
    selection.to_csv(args.output / "laptop_selected.csv", index=False)
    orders.to_parquet(args.output / "orders.parquet", index=False)
    (args.output / "replay.json").write_text(
        json.dumps(
            {
                "laptop": home_coverage,
                "pi": pi_coverage,
                "fee_ticks": FEE,
                "latency_ms": LATENCY,
                "entry_lifetime_ms": ENTRY_LIFETIME,
                "laptop_selected_beats_cash": bool(chosen.net > 0),
                "assets": orders.asset.unique().tolist(),
            },
            indent=2,
        )
        + "\n"
    )
    print(result.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("laptop", "pi-metadata", "pi-quotes", "pi-raw", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Set a positive worker count")
    run(args)


if __name__ == "__main__":
    main()
