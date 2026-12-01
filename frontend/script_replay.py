"""Receive-time tick replay for compiled prediction scripts."""

import numpy as np
import pandas as pd

from frontend.engine import daily_sharpe, read_parts, replay_snapshot
from frontend.market_viewer import recorded_strikes, sources_for
from frontend.portfolio_replay import simulate
from frontend.strategy_runtime import validate_artifact


def settlement_sharpe_stats(points, capital, start_ms, end_ms):
    """Daily marked-equity returns; days with no observation retain the last mark."""
    timestamps = np.asarray([p["time"] for p in points], dtype=float)
    equities = np.asarray([p["equity"] for p in points], dtype=float)
    previous = float(capital)
    returns = []
    for boundary in range(start_ms + 86400000, end_ms + 1, 86400000):
        # Events at midnight belong to the new UTC day, as in the risk baseline.
        index = np.searchsorted(timestamps, boundary / 1000, side="left") - 1
        current = equities[index] if index >= 0 else previous
        if previous <= 0:
            return {"sharpe": None, "sharpe_reason": "A day started with nonpositive equity"}
        returns.append(current / previous - 1)
        previous = current
    return daily_sharpe(returns)


def run(
    artifact,
    start,
    end,
    capital=10000.0,
    fee_cents=1.0,
    *,
    book_age_ms=60000,
    spot_age_ms=60000,
    latency_ms=0,
    settlement_delay_ms=0,
    fee_model="fixed",
):
    validate_artifact(artifact)
    strategy = artifact["strategy"]
    duration = strategy["contract_duration"]
    snapshot = replay_snapshot()
    sources = sources_for(duration, snapshot)
    start_ms, end_ms = int(start.timestamp() * 1000), int(end.timestamp() * 1000)
    markets = read_parts("markets", ["ticker", "open_time", "close_time", "recv"], sources=sources)
    settlements = read_parts("settlements", ["ticker", "result"], sources=sources)
    settlements = settlements[settlements.result.isin(["yes", "no"])].drop_duplicates(
        ["ticker", "result"]
    )
    markets["open_ms"] = (
        pd.to_datetime(markets.open_time, utc=True, errors="coerce").astype("int64") // 10**6
    )
    markets["close_ms"] = (
        pd.to_datetime(markets.close_time, utc=True, errors="coerce").astype("int64") // 10**6
    )
    prefix = tuple(f"KX{a}{'15M' if duration == '15m' else 'D'}-" for a in strategy["assets"])
    length = (15 if duration == "15m" else 60) * 60000
    markets = markets[
        markets.ticker.str.startswith(prefix, na=False)
        & (markets.open_ms >= start_ms)
        & (markets.close_ms <= end_ms)
        & (markets.close_ms - markets.open_ms == length)
    ]
    markets = markets.sort_values("recv").drop_duplicates("ticker")
    settlements = settlements[settlements.ticker.isin(markets.ticker)]
    if settlements.ticker.duplicated().any():
        raise ValueError("Conflicting final settlement results in recorded data.")
    strikes = recorded_strikes(markets.ticker, with_times=True, snapshot=snapshot)
    markets["strike"] = markets.ticker.map({k: v[0] for k, v in strikes.items()})
    markets["strike_known_ms"] = markets.ticker.map({k: v[1] for k, v in strikes.items()})
    all_known_markets = markets.dropna(subset=["strike"]).copy()
    markets = all_known_markets.merge(settlements, on="ticker")
    markets = markets[markets.result.isin(["yes", "no"])].copy()
    if markets.empty:
        raise ValueError(
            "No settled markets with recorded strikes for the selected dates and assets."
        )
    quotes = read_parts(
        "wb_quote",
        ["symbol", "recv", "yes_bid", "no_bid", "yes_bid_sz", "no_bid_sz"],
        [
            ("symbol", "in", markets.ticker.tolist()),
            ("recv", ">=", start_ms),
            ("recv", "<", end_ms),
        ],
        sources=sources,
    )
    quotes = quotes.sort_values("recv", kind="stable").drop_duplicates(
        ["symbol", "recv", "yes_bid", "no_bid", "yes_bid_sz", "no_bid_sz"]
    )
    books = {name: df for name, df in quotes.groupby("symbol", sort=False)}
    del quotes
    selected = []
    missing_books = 0
    for row in markets.itertuples():
        book = books.get(row.ticker)
        if book is None or book[(book.recv >= row.open_ms) & (book.recv < row.close_ms)].empty:
            missing_books += 1
        else:
            selected.append((row, book))
    spot_data = {}
    for asset in strategy["assets"]:
        prefix = f"KX{asset}{'15M' if duration == '15m' else 'D'}-"
        if not markets.ticker.str.startswith(prefix).any():
            raise ValueError(f"{asset}: no settled markets with recorded strikes.")
        spot = read_parts(
            "cb_ticker",
            ["product", "recv", "ts", "bid", "ask"],
            [
                ("product", "=", asset + "-USD"),
                ("recv", ">=", start_ms - 86400000),
                ("recv", "<", end_ms),
            ],
            sources=sources_for("15m", snapshot),
        )
        spot = spot.dropna(subset=["recv"]).sort_values("recv", kind="stable").drop_duplicates()
        if (
            spot.empty
            or not (
                np.isfinite(spot.bid)
                & np.isfinite(spot.ask)
                & (spot.bid > 0)
                & (spot.ask >= spot.bid)
            ).any()
        ):
            raise ValueError(f"{asset}: no Coinbase quotes in the selected period.")
        spot_data[asset] = (
            spot.recv.to_numpy(dtype="int64"),
            spot.bid.to_numpy(dtype=float),
            spot.ask.to_numpy(dtype=float),
        )
    result = simulate(
        artifact,
        selected,
        spot_data,
        start_ms,
        end_ms,
        capital,
        fee_cents,
        book_age_ms=book_age_ms,
        spot_age_ms=spot_age_ms,
        latency_ms=latency_ms,
        settlement_delay_ms=settlement_delay_ms,
        universe=all_known_markets,
        fee_model=fee_model,
    )
    result.update(settlement_sharpe_stats(result["points"], capital, start_ms, end_ms))
    result["detail"] += f", {missing_books} markets without quote books"
    return result
