"""Local historical simulations using recorded receive times."""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from django.conf import settings

from frontend.grading_demo import DEMO_CAPTURE
from frontend.kaggle_snapshot import current_snapshot

DATA = Path(__file__).resolve().parent.parent / "backend/data"
SOURCES = [
    DATA / "pi_kaggle_refresh_20261119/parquet_shock",
    *[DATA / f"pi_kaggle_refresh_{date}/parquet" for date in ("20261122", "20261124", "20261125")],
]


def replay_snapshot():
    if settings.configured and settings.TRADEMATIC_DEMO_MODE:
        return DEMO_CAPTURE
    return current_snapshot()


def replay_sources(duration="15m", snapshot=None):
    if duration == "hourly":
        legacy = [DATA / "pi_kaggle_refresh_20261119/parquet_hourly", DATA / "frontend_hourly"]
        if snapshot is None and not all(
            (legacy[1] / f"{name}.parquet").exists()
            for name in ("markets", "settlements", "wb_quote")
        ):
            raise ValueError("Hourly data is missing. Fetch the Kaggle snapshot in Market Viewer.")
    elif duration == "15m":
        legacy = SOURCES
    else:
        raise ValueError("Invalid duration.")
    if snapshot == DEMO_CAPTURE:
        return [snapshot / "parquet"]
    return [*legacy, snapshot / "parquet"] if snapshot else legacy


def read_parts(name, columns, filters=None, sources=None):
    parts = []
    for source in replay_sources(snapshot=replay_snapshot()) if sources is None else sources:
        path = source / f"{name}.parquet"
        if path.exists():
            parts.append(pd.read_parquet(path, columns=columns, filters=filters))
    if not parts:
        raise ValueError("No recorded data found.")
    return pd.concat(parts, ignore_index=True).drop_duplicates()


def coin(params, start, end):
    symbol = params["asset"] + "-USD"
    df = read_parts(
        "cb_ticker",
        ["product", "recv", "bid", "ask"],
        [("product", "=", symbol), ("recv", ">=", start), ("recv", "<", end)],
    )
    df = df.dropna().query("bid > 0 and ask >= bid").sort_values("recv").drop_duplicates("recv")
    df["minute"] = df.recv // 60000
    df = df.groupby("minute", sort=True).last().reset_index()
    if len(df) < params["lookback"] + 2:
        raise ValueError("Not enough recorded prices in this range.")
    cash = params["capital"]
    units = 0.0
    trades = 0
    peak = cash
    drawdown = 0.0
    points = []
    fee = params["fee"] / 10000
    allocation = params["allocation"] / 100
    entry_price, entry_index, cooldown_until = 0.0, 0, 0
    entry_cost, wins, completed = 0.0, 0, 0
    for i, row in enumerate(df.itertuples(index=False)):
        # Never carry an open position across a missing minute.
        if i and row.minute - df.minute.iloc[i - 1] > 1 and units:
            prev = df.iloc[i - 1]
            proceeds = units * prev.bid * (1 - fee)
            cash += proceeds
            wins += proceeds > entry_cost
            completed += 1
            units = 0
            trades += 1
        contiguous = (
            i > params["lookback"]
            and row.minute - df.minute.iloc[i - params["lookback"] - 1] == params["lookback"] + 1
        )
        desired = False
        if contiguous:
            a = df.iloc[i - 1]
            b = df.iloc[i - params["lookback"] - 1]
            change = ((a.bid + a.ask) / (b.bid + b.ask) - 1) * 100
            desired = (
                change >= params["threshold"]
                if params["rule"] == "momentum"
                else change <= -params["threshold"]
            )
        if units:
            move = (row.bid / entry_price - 1) * 100
            if (
                (params["stop_loss"] and move <= -params["stop_loss"])
                or (params["take_profit"] and move >= params["take_profit"])
                or (params["max_hold"] and i - entry_index >= params["max_hold"])
            ):
                desired = False
                cooldown_until = i + params["cooldown"] + 1
        if desired and not units and i >= cooldown_until:
            spend = cash * allocation
            units = spend / (row.ask * (1 + fee))
            cash -= spend
            entry_price, entry_index = row.ask, i
            entry_cost = spend
            trades += 1
        elif not desired and units:
            proceeds = units * row.bid * (1 - fee)
            cash += proceeds
            wins += proceeds > entry_cost
            completed += 1
            units = 0
            trades += 1
        equity = cash + units * row.bid * (1 - fee)
        peak = max(peak, equity)
        drawdown = max(drawdown, (peak - equity) / peak * 100)
        points.append({"time": int(row.minute * 60), "equity": round(equity, 2)})
    return {
        "points": points,
        "return_pct": (equity / params["capital"] - 1) * 100,
        "trades": trades,
        "wins": wins,
        "completed": completed,
        "drawdown": drawdown,
        "detail": f"{len(df):,} observed minutes; gaps force an exit at the last observed bid.",
    }


def prediction(params, start, end):
    asset = params["asset"]
    hourly = params["duration"] == "hourly"
    prefix = f"KX{asset}D-" if hourly else f"KX{asset}15M-"
    sources = replay_sources(params["duration"], snapshot=replay_snapshot())
    markets = read_parts("markets", ["ticker", "open_time", "close_time", "recv"], sources=sources)
    markets = markets[markets.ticker.str.startswith(prefix, na=False)].copy()
    markets["open_ms"] = (
        pd.to_datetime(markets.open_time, utc=True, errors="coerce").astype("int64") // 10**6
    )
    markets["close_ms"] = (
        pd.to_datetime(markets.close_time, utc=True, errors="coerce").astype("int64") // 10**6
    )
    markets = markets.sort_values("recv").drop_duplicates("ticker")
    duration_ms = 60 * 60000 if hourly else 15 * 60000
    markets = markets[(markets.close_ms - markets.open_ms) == duration_ms]
    markets["decision"] = (
        markets.close_ms - params["entry_minute"] * 60000
        if params["entry_basis"] == "before_close"
        else markets.open_ms + params["entry_minute"] * 60000
    )
    markets["arrival"] = markets.decision + params["latency"]
    markets = markets[markets.arrival < markets.close_ms]
    markets = markets[
        (markets.decision >= start) & (markets.close_ms <= end) & (markets.recv <= markets.decision)
    ]
    settlements = read_parts("settlements", ["ticker", "result"], sources=sources).drop_duplicates(
        "ticker"
    )
    markets = markets.merge(settlements, on="ticker")
    markets = markets[markets.result.isin(["yes", "no"])]
    if markets.empty:
        raise ValueError(
            "No settled contracts for this market and date range. Check that the hourly cache is prepared."
        )
    quotes = read_parts(
        "wb_quote",
        ["symbol", "recv", "yes_bid", "no_bid", "yes_bid_sz", "no_bid_sz"],
        [("recv", ">=", start - 300000), ("recv", "<", end)],
        sources=sources,
    )
    quotes = (
        quotes[quotes.symbol.isin(markets.ticker)]
        .drop_duplicates(["symbol", "recv", "yes_bid", "no_bid"])
        .sort_values("recv")
    )
    markets = markets.sort_values("arrival")
    joined = pd.merge_asof(
        markets,
        quotes,
        left_on="arrival",
        right_on="recv",
        left_by="ticker",
        right_by="symbol",
        direction="backward",
        tolerance=int(params["max_age"] * 1000),
        suffixes=("_market", "_quote"),
    )
    joined = joined.dropna(subset=["yes_bid", "no_bid"])
    joined = joined[
        (joined.yes_bid >= 0) & (joined.no_bid >= 0) & (joined.yes_bid + joined.no_bid <= 1)
    ]
    if params["side"] == "yes":
        side = pd.Series("yes", index=joined.index)
    elif params["side"] == "no":
        side = pd.Series("no", index=joined.index)
    elif params["side"] == "favorite":
        side = pd.Series(np.where(joined.yes_bid >= joined.no_bid, "yes", "no"), index=joined.index)
    else:
        side = pd.Series(np.where(joined.yes_bid < joined.no_bid, "yes", "no"), index=joined.index)
    joined["side"] = side
    joined["ask"] = np.where(side == "yes", 1 - joined.no_bid, 1 - joined.yes_bid)
    joined["size"] = np.where(side == "yes", joined.no_bid_sz, joined.yes_bid_sz)
    joined = joined[
        (joined["ask"] >= params["min_price"] / 100)
        & (joined["ask"] <= params["max_price"] / 100)
        & (joined["size"] >= params["contracts"])
        & ((1 - joined.yes_bid - joined.no_bid) * 100 <= params["max_spread"])
    ].copy()
    if joined.empty:
        raise ValueError("No contracts matched the quote, price and size filters.")
    fee_model = params.get("fee_model", "fixed")
    if fee_model == "kalshi":
        # Kalshi rounds fee plus position cost up to the next centicent.
        cost = joined["ask"] * params["contracts"]
        fees = np.ceil((cost + 0.07 * cost * (1 - joined["ask"])) * 10000 - 1e-9) / 10000 - cost
    elif fee_model == "polymarket":
        rate = 0.05 if params["asset"] == "BTC" and not hourly else 0.01
        fees = (params["contracts"] * rate * joined["ask"] * (1 - joined["ask"])).round(5)
    else:
        fees = params["contract_fee"] / 100 * params["contracts"]
    joined["pnl"] = ((joined.side == joined.result).astype(int) - joined["ask"]) * params[
        "contracts"
    ] - fees
    joined = joined.sort_values("close_ms")
    equity = params["capital"]
    peak = equity
    drawdown = 0
    points = []
    for row in joined.itertuples():
        equity += row.pnl
        peak = max(peak, equity)
        drawdown = max(drawdown, (peak - equity) / peak * 100)
        points.append({"time": int(row.close_ms // 1000), "equity": round(equity, 2)})
    return {
        "points": points,
        "return_pct": (equity / params["capital"] - 1) * 100,
        "trades": len(joined),
        "wins": int((joined.pnl > 0).sum()),
        "completed": len(joined),
        "drawdown": drawdown,
        "detail": f"{len(joined):,} filled contracts out of {len(markets):,} settled eligible markets; net win rate {(joined.pnl > 0).mean() * 100:.1f}%.",
    }


def daily_sharpe(returns):
    if len(returns) < 2:
        return {"sharpe": None, "sharpe_reason": "Needs at least 2 daily returns"}
    if min(returns) == max(returns):
        return {"sharpe": None, "sharpe_reason": "Daily returns have zero volatility"}
    volatility = np.std(returns, ddof=1)
    return {
        "sharpe": float(np.mean(returns) / volatility * np.sqrt(365)),
        "sharpe_reason": None,
    }


def combine(results, capital, start, end):
    """Combine independent equal-capital asset sleeves at their observed timestamps."""
    sleeve = capital / len(results)
    changes = []
    for index, result in enumerate(results):
        for point in result["points"]:
            changes.append((point["time"], index, point["equity"]))
    changes.sort(key=lambda item: item[0])
    values = [sleeve] * len(results)
    points = [{"time": start // 1000, "equity": round(capital, 2)}]
    for time, index, equity in changes:
        values[index] = equity
        total = round(sum(values), 2)
        if points[-1]["time"] == time:
            points[-1]["equity"] = total
        else:
            points.append({"time": time, "equity": total})
    peak = capital
    drawdown = 0.0
    for point in points:
        peak = max(peak, point["equity"])
        drawdown = max(drawdown, (peak - point["equity"]) / peak * 100)
    # Calculate daily returns only across consecutive UTC dates with observations.
    daily = {}
    for point in points[1:]:
        daily[point["time"] // 86400] = point["equity"]
    dates = sorted(daily)
    returns = [
        daily[b] / daily[a] - 1 for a, b in itertools.pairwise(dates) if b == a + 1 and daily[a] > 0
    ]
    wins = sum(r["wins"] for r in results)
    completed = sum(r["completed"] for r in results)
    return {
        "points": points,
        "return_pct": (points[-1]["equity"] / capital - 1) * 100,
        "trades": sum(r["trades"] for r in results),
        "drawdown": drawdown,
        **daily_sharpe(returns),
        "win_rate": 100 * wins / completed if completed else None,
        "detail": " | ".join(r["detail"] for r in results),
    }
