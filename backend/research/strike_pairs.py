"""Replay two limit buys on strictly ordered strikes sharing an asset and hourly expiry."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .hourly_ladder import HOUR, MARKET_COLUMNS, hourly_markets
from .settlement_replay import ASSETS, FEE, MINUTE, TICK_DELAY, market_windows

# Per pair, above the two opening fees. The rule is the same in every period.
MIN_PAIR_PROFIT = 0.01
MAX_AGE = 1_000
GRID = 100
QUOTE_COLS = ["symbol", "recv", "ts", "no_bid", "yes_bid", "no_bid_sz", "yes_bid_sz"]
SIDES = ("yes", "no")


def metadata(frame, recorded, *, hourly_expiries_only=True):
    hour = hourly_markets(frame)
    short = market_windows(frame.loc[frame.strike_type.eq("greater_or_equal")]).copy()
    short["strike"] = pd.to_numeric(short.floor_strike, errors="coerce")
    markets = pd.concat([hour, short], ignore_index=True)
    markets = markets.loc[markets.strike.gt(0)].copy()
    if hourly_expiries_only:
        markets = markets.loc[markets.close_ms.mod(HOUR).eq(0)].copy()
    markets["known"] = markets.recv if recorded else markets.open_ms
    if markets.groupby("ticker").strike.nunique().gt(1).any():
        raise ValueError("A discovered strike changed")
    return markets.sort_values("known", kind="stable").drop_duplicates("ticker")


def history(root, asset):
    markets, panels = [], []
    for prefix in ("hourly_", ""):
        path = root / "kalshi"
        bids = pd.read_csv(
            path / f"candles_{prefix}{asset}USD.csv",
            usecols=["ticker", "end_ts", "yes_bid", "yes_ask"],
        )
        cols = ["ticker", "floor_strike", "open_time", "close_time", "result"]
        if prefix:
            cols.append("strike_type")
        m = pd.read_csv(path / f"markets_{prefix}{asset}USD.csv", usecols=cols)
        if not prefix:
            m["strike_type"] = "greater_or_equal"
        markets.append(metadata(m.loc[m.ticker.isin(bids.ticker.unique())], False))
        panels.append(bids)
    markets = pd.concat(markets, ignore_index=True)
    books = pd.concat(panels, ignore_index=True).merge(
        markets[["ticker", "open_ms", "close_ms"]], on="ticker", validate="many_to_one"
    )
    books["clock"] = books.end_ts * 1000
    books = books.loc[books.clock.gt(books.open_ms) & books.clock.lt(books.close_ms)].copy()
    if not markets.empty:
        # A 15-minute contract can participate only in a ladder with an hourly market.
        has_hour = markets.loc[(markets.close_ms - markets.open_ms).eq(HOUR), "close_ms"]
        markets = markets.loc[markets.close_ms.isin(has_hour)]
    books["no"] = 1 - books.yes_bid
    books["yes"] = books.yes_ask
    crossed = books.yes_bid.gt(books.yes_ask + 1e-8)
    books[["yes", "no"]] = books[["yes", "no"]].mask(crossed, axis=0)
    for side in SIDES:
        books[side] = books[side].where(books[side].between(0, 1, inclusive="neither"))
    return markets, books


def recorded(root, extra_books, asset, *, hourly_expiries_only=True):
    m = pd.read_parquet(root / "markets.parquet", columns=[*MARKET_COLUMNS, "type", "recv"])
    m = metadata(m.loc[m.type.eq("market")], True, hourly_expiries_only=hourly_expiries_only)
    m = m.loc[m.asset.eq(asset)]
    st = pd.read_parquet(root / "settlements.parquet", columns=["ticker", "result", "type"])
    st = st.loc[st.type.eq("settlement") & st.result.isin(["yes", "no"]), ["ticker", "result"]]
    m = m.merge(st.drop_duplicates(), on="ticker", how="left", validate="one_to_one")
    return m, load_books([root, *extra_books], m.ticker)


def load_books(paths, tickers):
    frames = []
    for path in paths:
        df = pd.read_parquet(
            path / "wb_quote.parquet",
            columns=QUOTE_COLS,
            filters=[("symbol", "in", tickers.tolist())],
        )
        frames.append(df)
    books = pd.concat(frames, ignore_index=True).rename(columns={"symbol": "ticker"})
    books = books.dropna(subset=["recv", "ts"]).sort_values(["recv", "ts"], kind="stable")
    # For both clocks, a late or clock-inconsistent packet cannot move the book back.
    books = books.loc[books.ts.le(books.recv)]
    books = books.loc[books.ts.ge(books.groupby("ticker", sort=False).ts.cummax())].copy()
    crossed = books.yes_bid.add(books.no_bid).gt(1 + 1e-8)
    for side, bid in zip(SIDES, ["no_bid", "yes_bid"], strict=True):
        px = 1 - books[bid]
        books[side] = px.where(
            px.between(0, 1, inclusive="neither") & books[bid + "_sz"].ge(1) & ~crossed
        )
    return books


def tick_matrix(markets, per_symbol, clocks, time_field, next_packet=False):
    """As-of book, or first venue packet strictly after arrival for the stress scenario."""
    shape = (len(clocks), len(markets))
    prices = [np.full(shape, np.nan) for _ in SIDES]
    for j, m in enumerate(markets.itertuples()):
        q = per_symbol.get(m.ticker)
        if q is None or not len(q):
            continue
        stamp = q[time_field].to_numpy()
        idx = np.searchsorted(stamp, clocks, side="right")
        if not next_packet:
            idx -= 1
        valid = (idx >= 0) & (idx < len(q)) & (clocks >= m.known) & (clocks >= m.open_ms)
        idx = np.clip(idx, 0, len(q) - 1)
        age = clocks - q.ts.to_numpy()[idx]
        valid &= (np.abs(age) <= MAX_AGE) & (q.ts.to_numpy()[idx] < m.close_ms)
        for side, matrix in zip(SIDES, prices, strict=True):
            matrix[:, j] = np.where(valid, q[side].to_numpy()[idx], np.nan)
    return prices


def first_pair(yes, no, strikes):
    """Choose the first qualifying timestamp, then the largest minimum payoff at that time."""
    # Columns are sorted by strike. Equal strikes are excluded because the
    # hourly uses strict inequality and the 15-minute contract includes ties.
    left = np.searchsorted(strikes, strikes, side="left") - 1
    lower_ask = np.minimum.accumulate(np.where(np.isfinite(yes), yes, np.inf), axis=1)
    costs = lower_ask[:, left.clip(min=0)] + np.where(np.isfinite(no), no, np.inf)
    costs[:, left < 0] = np.inf
    eligible = np.flatnonzero(costs.min(axis=1) <= 1 - 2 * FEE - MIN_PAIR_PROFIT + 1e-9)
    if not len(eligible):
        return None
    i = eligible[0]
    upper = costs[i].argmin()
    lower = np.nanargmin(yes[i, : left[upper] + 1])
    return int(i), int(lower), int(upper)


def settle_pair(markets, index, limits, prices):
    record = {}
    for side, j, limit, px in zip(SIDES, index, limits, prices, strict=True):
        m = markets.iloc[j]
        fill = bool(np.isfinite(px) and px <= limit + 1e-9)
        pnl = (
            float(m.result == side) - px - FEE
            if fill and m.result in ("yes", "no")
            else np.nan
            if fill
            else 0.0
        )
        record.update(
            {
                f"{side}_ticker": m.ticker,
                f"{side}_strike": m.strike,
                f"{side}_limit": limit,
                f"{side}_fill": fill,
                f"{side}_entry": px if fill else np.nan,
                f"{side}_result": m.result,
                f"{side}_pnl": pnl,
            }
        )
    record["fills"] = int(record["yes_fill"]) + int(record["no_fill"])
    record["net_pnl"] = record["yes_pnl"] + record["no_pnl"]
    record["minimum_pair_profit_at_signal"] = 1 - sum(limits) - 2 * FEE
    return record


def replay(markets, books, source, ticks):
    decisions, universe = [], []
    groups = dict(tuple(books.groupby("ticker" if ticks else "close_ms", sort=False)))
    for (asset, close), ladder in markets.groupby(["asset", "close_ms"]):
        m = ladder.sort_values(["strike", "ticker"]).reset_index(drop=True)
        if len(m) < 2 or not (m.close_ms - m.open_ms).eq(HOUR).any():
            continue
        if ticks:
            clocks = np.arange(close - HOUR, close - TICK_DELAY, GRID)
            yes, no = tick_matrix(m, groups, clocks, "recv")
        else:
            q = groups.get(close)
            if q is None:
                continue
            clocks = np.arange(close - HOUR + MINUTE, close - MINUTE, MINUTE)
            by_side = {
                s: q.pivot(index="clock", columns="ticker", values=s)
                .reindex(index=np.append(clocks, close - MINUTE), columns=m.ticker)
                .to_numpy()
                for s in SIDES
            }
            yes, no = (by_side[s][:-1] for s in SIDES)
        strikes = m.strike.to_numpy()
        pos = np.searchsorted(strikes, strikes, side="left")
        prefix = np.maximum.accumulate(np.isfinite(yes), axis=1)
        usable = (np.isfinite(no) & prefix[:, (pos - 1).clip(min=0)] & (pos > 0)).any(axis=1)
        universe.append(
            {
                "source": source,
                "asset": asset,
                "close_ms": close,
                "paired_observations": int(usable.sum()),
            }
        )
        pick = first_pair(yes, no, strikes)
        if pick is None:
            continue
        i, low, high = pick
        entries = (low, high)
        limits = (yes[i, low], no[i, high])
        scenarios = {}
        if ticks:
            arrival = np.array([clocks[i] + TICK_DELAY])
            legs = m.iloc[[low, high]]
            for scenario, after in (("100ms", False), ("next_update_after_100ms", True)):
                a, b = tick_matrix(legs, groups, arrival, "ts", next_packet=after)
                scenarios[scenario] = (a[0, 0], b[0, 1])
        else:
            scenarios["displayed"] = limits
            scenarios["next_minute"] = (by_side["yes"][i + 1, low], by_side["no"][i + 1, high])
        for scenario, prices in scenarios.items():
            row = settle_pair(m, entries, limits, prices)
            decisions.append(
                dict(
                    source=source,
                    asset=asset,
                    close_ms=close,
                    decision_ms=clocks[i],
                    scenario=scenario,
                    **row,
                )
            )
    return decisions, universe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument(
        "--recording",
        type=Path,
        action="append",
        default=[],
        help="Parquet directory. A sibling parquet_shock supplies 15m quotes for parquet_hourly.",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("select a new output directory")
    rows, coverage = [], []
    for asset in ASSETS:
        sources = [("history", *history(args.history, asset), False)]
        for root in args.recording:
            extra = [root.with_name("parquet_shock")] if root.name == "parquet_hourly" else []
            sources.append((root.parent.name, *recorded(root, extra, asset), True))
        for name, m, q, ticks in sources:
            trades, counts = replay(m, q, name, ticks)
            rows.extend(trades)
            coverage.extend(counts)
        del sources
    args.output.mkdir(parents=True)
    trade = pd.DataFrame(rows)
    counts = pd.DataFrame(coverage)
    counts.to_csv(args.output / "coverage.csv", index=False)
    trade.to_csv(args.output / "decisions.csv", index=False)
    print(counts.loc[counts.paired_observations.gt(0)].groupby("source").size().to_string())
    if len(trade):
        print(
            trade.groupby(["source", "scenario", "fills"], dropna=False)
            .net_pnl.agg(["size", "count", "sum"])
            .to_string()
        )


if __name__ == "__main__":
    main()
