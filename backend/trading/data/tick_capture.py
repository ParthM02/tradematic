"""Build point-in-time minute inputs from the recorded Webull and Coinbase tape."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from backend.recorder.records import hour_files, iter_records
from backend.research.settlement_replay import attach_recorded_results, market_windows
from backend.research.strike_pairs import load_books
from backend.trading.data.minute import ASSETS, MINUTE, MinuteSource

MINUTE_MS = MINUTE * 1000


def capture_markets(metadata):
    cols = ["ticker", "open_time", "close_time", "strike_type", "floor_strike", "recv", "type"]
    rows = pd.read_parquet(metadata / "markets.parquet", columns=cols)
    rows = market_windows(rows[rows.type.eq("market") & rows.strike_type.eq("greater_or_equal")])
    rows["strike"] = pd.to_numeric(rows.floor_strike, errors="coerce")
    rows = rows.loc[rows.strike.gt(0) & rows.recv.notna() & rows.recv.lt(rows.close_ms)]
    if rows.groupby("ticker").strike.nunique().gt(1).any():
        raise ValueError("Recorded market strike changed")
    rows = rows.sort_values("recv", kind="stable").drop_duplicates("ticker")
    rows = attach_recorded_results(rows, metadata).rename(columns={"recv": "known_ms"})
    rows["outcome"] = rows.result.map({"yes": 1, "no": 0})
    return rows


def book_rows(book, clocks, time_field, max_age):
    """Select the latest packet strictly before each clock; stale packets stay missing."""
    stamps = book[time_field].to_numpy()
    if not len(stamps):
        return np.full(len(clocks), -1, dtype=int)
    indices = np.searchsorted(stamps, clocks, side="left") - 1
    age = clocks - book.ts.to_numpy()[indices]
    return np.where((indices >= 0) & (age >= 0) & (age <= max_age), indices, -1)


def _read_prints(path):
    rows = []
    for record in iter_records(path):
        if record["type"] != "event-tick":
            continue
        data = record["data"]
        ticker = data.get("basic", {}).get("symbol", "")
        if not ticker.startswith(tuple(f"KX{asset}15M-" for asset in ASSETS)):
            continue
        if not data.get("trade_id") or not data.get("time"):
            continue
        try:
            rows.append(
                (
                    ticker,
                    data["trade_id"],
                    int(data["time"]),
                    record["recv_ns"],
                    float(data["yes_price"]),
                    float(data["volume"]),
                    data.get("side"),
                    data.get("basic", {}).get("timestamp"),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return pd.DataFrame(
        rows,
        columns=["ticker", "trade_id", "ts", "recv_ns", "price", "qty", "taker", "published_ms"],
    )


def trade_minutes(root, markets, workers):
    paths = hour_files(root, "webull")
    if not paths:
        raise ValueError(f"No Webull trade print files under {root}")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        trades = pd.concat(pool.map(_read_prints, paths), ignore_index=True)
    trades = trades.merge(
        markets[["ticker", "open_ms", "close_ms"]], on="ticker", validate="many_to_one"
    )
    end = (trades.ts // MINUTE_MS + 1) * MINUTE_MS
    received = trades.recv_ns // 1_000_000
    valid = (
        trades.ts.ge(trades.open_ms)
        & trades.ts.lt(trades.close_ms)
        & received.ge(trades.ts)
        & received.lt(end)
        & np.isfinite(trades.qty)
        & trades.qty.gt(0)
        & trades.price.between(0, 1)
    )
    trades = trades.loc[valid].assign(end_ts=end[valid] // 1000)
    trades = trades.sort_values("recv_ns", kind="stable").drop_duplicates(["ticker", "trade_id"])
    trades = trades.sort_values(["ts", "recv_ns"], kind="stable")
    return trades.groupby(["ticker", "end_ts"]).agg(
        last_price=("price", "last"), volume=("qty", "sum")
    )


def _minute_quotes(market, book, max_age):
    end_ts = np.arange(market.open_ms, market.close_ms, MINUTE_MS)
    indices = book_rows(book, end_ts, "recv", max_age)
    valid = (
        (indices >= 0)
        & (end_ts > market.known_ms)
        & (book.ts.to_numpy()[indices] >= market.open_ms)
    )
    bids = book[["yes_bid", "no_bid"]].to_numpy()[indices]
    bids[~valid, :] = np.nan
    yes_bid, no_bid = bids.T
    return pd.DataFrame(
        {
            "yes_bid": yes_bid,
            "yes_ask": 1 - no_bid,
            "no_bid": no_bid,
            "no_ask": 1 - yes_bid,
            "ticker": market.ticker,
            "end_ts": end_ts // 1000,
        }
    )


def minute_source(root, metadata, quote_path, coinbase_bars, max_age, workers):
    markets = capture_markets(metadata)
    quotes = load_books([quote_path], markets.ticker)
    books = {name: rows for name, rows in quotes.groupby("ticker", sort=False)}
    markets = markets[markets.ticker.isin(books)].copy()
    trades = trade_minutes(root, markets, workers)
    spot_frame = pd.read_parquet(coinbase_bars)
    spot_frame["end_ts"] = (spot_frame.start_ms + MINUTE_MS) // 1000

    spot, contracts, candles = {}, {}, {}
    starts = None
    for asset in ASSETS:
        rows = markets[markets.asset.eq(asset)]
        idx = rows.open_ms // 1000
        contracts[asset] = rows[["ticker", "strike", "outcome", "known_ms"]].set_index(idx)
        if not contracts[asset].index.is_unique:
            raise ValueError(f"{asset} has ambiguous 15-minute windows")
        available = contracts[asset].dropna(subset=["outcome"]).index
        starts = available if starts is None else starts.intersection(available)
        spot[asset] = spot_frame.loc[spot_frame.asset.eq(asset)].set_index("end_ts")
        candles[asset] = (
            pd.concat([_minute_quotes(m, books[m.ticker], max_age) for m in rows.itertuples()])
            .join(trades, on=["ticker", "end_ts"])
            .set_index("end_ts")
        )
        # Zero observed prints is distinguishable from a minute with neither a book nor a print.
        live = candles[asset].yes_bid.notna() & candles[asset].no_bid.notna()
        candles[asset].loc[live, "volume"] = candles[asset].loc[live, "volume"].fillna(0)
    starts = starts.sort_values().to_numpy(dtype=np.int64)
    if not len(starts):
        raise ValueError("No synchronized quoted and settled 15-minute windows")
    return MinuteSource(spot, contracts, candles, starts, {}), books
