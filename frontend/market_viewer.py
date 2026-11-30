"""Recorded market and spot series for the market viewer."""

import math
from datetime import UTC, datetime, timedelta

import pandas as pd

from backend.recorder.records import hour_files, iter_records
from frontend.engine import DATA, SOURCES, read_parts


def sources_for(duration):
    if duration == "15m":
        return SOURCES
    if duration == "hourly":
        sources = [DATA / "pi_kaggle_refresh_20261119/parquet_hourly", DATA / "frontend_hourly"]
        if not all(
            (sources[1] / f"{name}.parquet").exists()
            for name in ("markets", "settlements", "wb_quote")
        ):
            raise ValueError("Hourly data cache is missing; see frontend/README.md.")
        return sources
    raise ValueError("Invalid duration.")


def recorded_strikes(tickers, *, with_times=False):
    """Read recorded contract metadata, rejecting conflicting strike values."""
    wanted = set(tickers)
    values = {}
    known_times = {}
    roots = [
        DATA / f"pi_kaggle_refresh_{date}"
        for date in ("20261119", "20261122", "20261124", "20261125")
    ]
    for root in roots:
        for path in hour_files(root, "markets"):
            for record in iter_records(path):
                market = record.get("data", {})
                ticker = market.get("ticker")
                if ticker not in wanted or record.get("type") != "market":
                    continue
                try:
                    strike = float(market.get("floor_strike"))
                except (ValueError, TypeError):
                    continue
                if math.isfinite(strike) and strike > 0:
                    values.setdefault(ticker, set()).add(strike)
                    received = record.get("recv_ns")
                    if isinstance(received, int):
                        known_times[ticker] = min(known_times.get(ticker, received), received)
    if with_times:
        return {
            ticker: (next(iter(strikes)), known_times[ticker] // 1_000_000)
            for ticker, strikes in values.items()
            if len(strikes) == 1 and ticker in known_times
        }
    return {ticker: next(iter(strikes)) for ticker, strikes in values.items() if len(strikes) == 1}


def list_markets(asset, duration, date):
    if asset not in ("BTC", "ETH", "SOL"):
        raise ValueError("Invalid asset.")
    try:
        day = datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=UTC)
    except ValueError as exc:
        raise ValueError("Choose a valid UTC date.") from exc
    start, end = int(day.timestamp() * 1000), int((day + timedelta(days=1)).timestamp() * 1000)
    source = sources_for(duration)
    prefix = f"KX{asset}15M-" if duration == "15m" else f"KX{asset}D-"
    df = read_parts("markets", ["ticker", "open_time", "close_time", "recv"], sources=source)
    df = df[df.ticker.str.startswith(prefix, na=False)].copy()
    df["open_ms"] = pd.to_datetime(df.open_time, utc=True, errors="coerce").astype("int64") // 10**6
    df["close_ms"] = (
        pd.to_datetime(df.close_time, utc=True, errors="coerce").astype("int64") // 10**6
    )
    length = (15 if duration == "15m" else 60) * 60000
    df = df[(df.open_ms >= start) & (df.open_ms < end) & (df.close_ms - df.open_ms == length)]
    df = df.sort_values("recv").drop_duplicates("ticker").sort_values(["open_ms", "ticker"])
    strikes = recorded_strikes(df.ticker)
    return [
        {
            "ticker": r.ticker,
            "open_ms": int(r.open_ms),
            "close_ms": int(r.close_ms),
            "strike": strikes.get(r.ticker),
        }
        for r in df.itertuples()
    ]


def series(asset, duration, date, ticker):
    markets = list_markets(asset, duration, date)
    market = next((m for m in markets if m["ticker"] == ticker), None)
    if market is None:
        raise ValueError("Market is not in the selected date and asset.")
    start, end = market["open_ms"], market["close_ms"]
    quotes = read_parts(
        "wb_quote",
        ["symbol", "recv", "yes_bid", "no_bid"],
        [("symbol", "=", ticker), ("recv", ">=", start), ("recv", "<", end)],
        sources=sources_for(duration),
    )
    quotes = quotes.sort_values("recv").drop_duplicates(["symbol", "recv", "yes_bid", "no_bid"])
    quotes["bucket"] = quotes.recv // 5000
    quotes = quotes.groupby("bucket", sort=True).tail(1)
    # An empty side stays empty; never forward-fill across missing books.
    quote_points = []
    for row in quotes.itertuples():
        yes_bid = float(row.yes_bid) if pd.notna(row.yes_bid) and 0 <= row.yes_bid <= 1 else None
        no_bid = float(row.no_bid) if pd.notna(row.no_bid) and 0 <= row.no_bid <= 1 else None
        if yes_bid is not None and no_bid is not None and yes_bid + no_bid > 1.000001:
            yes_bid = no_bid = None
        quote_points.append(
            {
                "time": int(row.recv),
                "bid": yes_bid,
                "ask": 1 - no_bid if no_bid is not None else None,
            }
        )
    spot = read_parts(
        "cb_ticker",
        ["product", "recv", "bid", "ask"],
        [("product", "=", asset + "-USD"), ("recv", ">=", start), ("recv", "<", end)],
    )
    spot = (
        spot.dropna(subset=["bid", "ask"])
        .query("bid > 0 and ask >= bid")
        .sort_values("recv")
        .drop_duplicates(["recv", "bid", "ask"])
    )
    spot["bucket"] = spot.recv // 5000
    spot = spot.groupby("bucket", sort=True).tail(1)
    spot_points = [
        {"time": int(r.recv), "price": (float(r.bid) + float(r.ask)) / 2} for r in spot.itertuples()
    ]
    return {"market": market, "quotes": quote_points, "spot": spot_points}
