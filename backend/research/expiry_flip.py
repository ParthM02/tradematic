"""Replay the fixed final-minute Coinbase flip signal and audit whether the limit was tradable."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .settlement_replay import (
    FEE,
    MAX_SPREAD,
    TICK_DELAY,
    attach_recorded_books,
    attach_recorded_results,
    market_windows,
    recorded_markets,
)
from .strike_pairs import load_books, tick_matrix

BUCKET = 100
WINDOW = 60_000
BUCKET_COUNT = WINDOW // BUCKET
SHOCK_LAG = 1_000 // BUCKET
QUOTE_SPOT_AGE = 500
AVERAGE_SPOT_AGE = 2_000
MIN_SHOCK_BPS = 2.0
TRADE_COLUMNS = ["symbol", "time", "yes_price", "no_price", "volume", "side", "trade_id"]
DECISION_COLUMNS = [
    "source",
    "ticker",
    "asset",
    "decision_ms",
    "close_ms",
    "buy_yes",
    "shock_bps",
    "limit",
    "result",
    "scenario",
    "fill",
    "entry",
    "net_pnl",
    "prints",
    "strict_cross_volume",
]


def before_ticks(ticks, clocks):
    received = ticks.recv.to_numpy()
    indexes = np.searchsorted(received, clocks, side="left") - 1
    source_time = ticks.ts.to_numpy()[indexes]
    bid, ask = ticks.bid.to_numpy()[indexes], ticks.ask.to_numpy()[indexes]
    age = np.where(indexes >= 0, clocks - source_time, np.inf)
    return (bid + ask) / 2, age


def market_flips(market, ticks):
    open_clock = np.arange(market.open_ms - WINDOW + BUCKET, market.open_ms + BUCKET, BUCKET)
    open_prices, open_age = before_ticks(ticks, open_clock)
    anchor = np.where(open_age <= AVERAGE_SPOT_AGE, open_prices, np.nan).mean()
    clock = np.arange(market.close_ms - WINDOW, market.close_ms - 2_000 + BUCKET, BUCKET)
    prices, age = before_ticks(ticks, clock)
    usable = np.where(age <= AVERAGE_SPOT_AGE, prices, np.nan)
    known_sum = np.r_[0.0, usable[1:].cumsum()]
    remaining = (market.close_ms - clock) / 1_000
    projection = (known_sum + (remaining * 1_000 / BUCKET) * usable) / BUCKET_COUNT
    now = slice(SHOCK_LAG, None)
    earlier = slice(None, -SHOCK_LAG)
    shock_bps = 10_000 * np.log(prices[now] / prices[earlier])
    ready = (
        np.isfinite(anchor)
        & np.isfinite(projection[now])
        & np.isfinite(projection[earlier])
        & (age[now] <= QUOTE_SPOT_AGE)
        & (age[earlier] <= QUOTE_SPOT_AGE)
    )
    current_side, prior_side = projection[now] >= anchor, projection[earlier] >= anchor
    crossed = current_side != prior_side
    shock = (np.abs(shock_bps) >= MIN_SHOCK_BPS) & (current_side == (shock_bps > 0))
    eligible = ready & crossed & shock
    first_eligible = eligible & ~np.r_[False, eligible[:-1]]
    first_eligible |= eligible & np.r_[False, current_side[1:] != current_side[:-1]]

    selected = clock[now][first_eligible]
    forecast = projection[now][first_eligible]
    return pd.DataFrame(
        {
            "ticker": market.ticker,
            "asset": market.asset,
            "open_ms": market.open_ms,
            "close_ms": market.close_ms,
            "decision_ms": selected,
            "shock_bps": shock_bps[first_eligible],
            "previous_projection_bps": 10_000 * (projection[earlier][first_eligible] / anchor - 1),
            "new_projection_bps": 10_000 * (forecast / anchor - 1),
            "buy_yes": current_side[first_eligible],
            "known_ms": market.known_ms,
        }
    ), bool(ready.any())


def discover(root, since):
    markets = market_windows(recorded_markets(root))
    markets = markets.loc[markets.open_ms.ge(since)]
    data = pd.read_parquet(
        root / "cb_ticker.parquet", columns=["product", "ts", "recv", "bid", "ask"]
    )
    events, coverage = [], []
    for asset, group in markets.groupby("asset"):
        spot = data.loc[
            data["product"].eq(f"{asset}-USD")
            & data.ts.le(data.recv)
            & data.bid.gt(0)
            & np.isfinite(data.ask)
            & data.ask.ge(data.bid)
        ].sort_values("recv", kind="stable")
        spot = spot.loc[spot.ts.ge(spot.ts.cummax())]
        for market in group.itertuples():
            flips, ready = market_flips(market, spot) if len(spot) else (pd.DataFrame(), False)
            if len(flips):
                flips = flips.loc[flips.decision_ms.gt(market.known_ms)]
            coverage.append(
                {
                    "ticker": market.ticker,
                    "asset": asset,
                    "open_ms": market.open_ms,
                    "spot_ready": ready,
                    "flip": not flips.empty,
                }
            )
            if not flips.empty:
                events.append(flips)
    if not events:
        return pd.DataFrame(), coverage
    rows = attach_recorded_books(pd.concat(events, ignore_index=True), root)
    rows = rows.loc[rows.midpoint.notna() & rows.spread.le(MAX_SPREAD + 1e-9)]
    rows = rows.sort_values("decision_ms").drop_duplicates("ticker").copy()
    rows["limit"] = np.where(rows.buy_yes, rows.yes_ask, rows.no_ask)
    return attach_recorded_results(rows, root), coverage


def trade_tape(root, rows):
    symbols = rows.ticker.tolist()
    if (root / "wb_tick.parquet").is_file():
        return pd.read_parquet(
            root / "wb_tick.parquet", columns=TRADE_COLUMNS, filters=[("symbol", "in", symbols)]
        )
    from backend.recorder.records import hour_files, hour_key, iter_records

    files = {hour_key(path): path for path in hour_files(root.parent, "webull")}
    if not files:
        raise ValueError(f"No native trade tape or raw Webull hours for {root}")
    ticks = []
    # All candidate windows finish before expiry, including at an hour boundary.
    for hour, g in rows.groupby(
        pd.to_datetime(rows.decision_ms, unit="ms", utc=True).dt.strftime("webull_%Y%m%dT%H")
    ):
        path = files.get(hour)
        if path is None:
            raise ValueError(f"No trade tape for {hour}")
        windows = g.groupby("ticker").decision_ms.agg(["min", "max"]).to_dict("index")
        for record in iter_records(path):
            if record["type"] != "event-tick" or record["src"] != "webull":
                continue
            d = record["data"]
            symbol = d["basic"]["symbol"]
            interval = windows.get(symbol)
            if interval and interval["min"] <= int(d["time"]) <= interval["max"] + 2_100:
                ticks.append(
                    {**{k: d[k] for k in TRADE_COLUMNS if k != "symbol"}, "symbol": symbol}
                )
    return pd.DataFrame(ticks, columns=TRADE_COLUMNS)


def trade_through(ticks, side, arrival, end, limit):
    # Trade times on these exports are second-granularity. Count only trade
    # seconds entirely inside the resting interval, avoiding ordering ambiguity.
    t = ticks.loc[ticks.time.ge(arrival) & (ticks.time + 1000).le(end)].drop_duplicates("trade_id")
    opposite = "no" if side == "yes" else "yes"
    qualifying = t.loc[t.side.eq(opposite) & t[side + "_price"].lt(limit - 1e-9)]
    return len(t), float(qualifying.volume.sum())


def replay(root, since):
    rows, coverage = discover(root, since)
    if rows.empty:
        return [], coverage
    books = load_books([root], rows.ticker)
    grouped = dict(tuple(books.groupby("ticker")))
    tape = trade_tape(root, rows)
    for col in ["time", "yes_price", "no_price", "volume"]:
        tape[col] = pd.to_numeric(tape[col], errors="coerce")
    decisions = []
    for r in rows.itertuples():
        side = "yes" if r.buy_yes else "no"
        m = pd.DataFrame(
            [
                {
                    "ticker": r.ticker,
                    "open_ms": r.open_ms,
                    "close_ms": r.close_ms,
                    "known": r.known_ms,
                }
            ]
        )
        at = r.decision_ms + TICK_DELAY
        source = {}
        source["receive_book"] = (
            getattr(r, side + "_ask_delayed")
            if getattr(r, side + "_ask_size_delayed") >= 1
            else np.nan
        )
        for name, following in [("venue_book", False), ("next_venue_update", True)]:
            ask = tick_matrix(m, grouped, np.array([at]), "ts", next_packet=following)
            source[name] = ask[0 if r.buy_yes else 1].item()
        prints, volume = trade_through(
            tape.loc[tape.symbol.eq(r.ticker)], side, at, min(at + 2000, r.close_ms), r.limit
        )
        source["strict_trade_through_2s"] = r.limit if volume >= 1 else np.nan
        for scenario, entry in source.items():
            fill = bool(np.isfinite(entry) and entry <= r.limit + 1e-9)
            decisions.append(
                {
                    "source": root.parent.name,
                    "ticker": r.ticker,
                    "asset": r.asset,
                    "decision_ms": r.decision_ms,
                    "close_ms": r.close_ms,
                    "buy_yes": r.buy_yes,
                    "shock_bps": r.shock_bps,
                    "limit": r.limit,
                    "result": r.result,
                    "scenario": scenario,
                    "fill": fill,
                    "entry": entry if fill else np.nan,
                    "net_pnl": float(side == r.result) - entry - FEE
                    if fill and r.result in ("yes", "no")
                    else np.nan,
                    "prints": prints,
                    "strict_cross_volume": volume,
                }
            )
    return decisions, coverage


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recording", type=Path, action="append", required=True)
    p.add_argument("--since", help="score only contracts opening on or after this UTC timestamp")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("select a new output directory")
    since = pd.to_datetime(args.since, utc=True).value // 1_000_000 if args.since else 0
    decisions, coverage = [], []
    for root in args.recording:
        d, c = replay(root, since)
        decisions.extend(d)
        coverage.extend({**x, "source": root.parent.name} for x in c)
    df = pd.DataFrame(decisions, columns=DECISION_COLUMNS)
    universe = pd.DataFrame(
        coverage, columns=["ticker", "asset", "open_ms", "spot_ready", "flip", "source"]
    )
    if universe.ticker.duplicated().any():
        p.error("recordings overlap; use the most complete snapshot for each interval")
    args.output.mkdir(parents=True)
    df.to_csv(args.output / "decisions.csv", index=False)
    universe.to_csv(args.output / "coverage.csv", index=False)
    stats = df.groupby("scenario").agg(
        signals=("ticker", "size"),
        fills=("fill", "sum"),
        settled=("net_pnl", "count"),
        net=("net_pnl", "sum"),
    )
    stats.to_csv(args.output / "results.csv")
    print(stats.to_string())


if __name__ == "__main__":
    main()
