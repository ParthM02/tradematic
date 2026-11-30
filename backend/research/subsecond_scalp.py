"""Event-time YES/NO scalps on recorded 15-minute BTC, ETH and SOL books."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from .settlement_replay import (
    FEE,
    TICK_DELAY,
    attach_recorded_results,
    market_windows,
    recorded_markets,
)
from .strike_pairs import load_books

MAX_AGE = 500
LOOKBACK = 250
HORIZONS = (250, 500, 750)
TAKER_RULES = ("spot_jump", "spot_and_depth")
MAKER = "inside_spread"
REPRICE = "quote_repricing"
EPS = 1e-9


@dataclass
class Book:
    ts: np.ndarray
    recv: np.ndarray
    ask: np.ndarray  # YES, NO; prices require at least one unit at that level
    bid: np.ndarray
    imbalance: np.ndarray

    @classmethod
    def from_frame(cls, q):
        ask = q[["yes", "no"]].to_numpy().T
        bid = 1 - ask[::-1]
        imbalance = (q.yes_bid_sz - q.no_bid_sz) / (q.yes_bid_sz + q.no_bid_sz)
        return cls(q.ts.to_numpy(), q.recv.to_numpy(), ask, bid, imbalance.to_numpy())

    def venue(self):
        # Only the last snapshot at a shared millisecond can establish a surviving quote.
        keep = np.r_[self.ts[1:] != self.ts[:-1], True]
        return Book(
            self.ts[keep],
            self.recv[keep],
            self.ask[:, keep],
            self.bid[:, keep],
            self.imbalance[keep],
        )

    def asof(self, time, *, receipt=False):
        clock = self.recv if receipt else self.ts
        idx = clock.searchsorted(time, side="right") - 1
        return np.where((idx >= 0) & (time - self.ts[idx] <= MAX_AGE), idx, -1)


@dataclass
class Spot:
    recv: np.ndarray
    ts: np.ndarray
    mid: np.ndarray
    volatility: pd.Series

    @classmethod
    def from_frame(cls, g):
        g = g.loc[g.ts.le(g.recv)].sort_values(["recv", "ts"], kind="stable")
        g = g.loc[g.ts.ge(g.ts.cummax())].drop_duplicates("recv", keep="last")
        mid = ((g.bid + g.ask) / 2).where(g.bid.gt(0) & g.ask.ge(g.bid))
        spot = cls(g.recv.to_numpy(), g.ts.to_numpy(), mid.to_numpy(), pd.Series(dtype=float))
        if len(g):
            clocks = np.arange((spot.recv[0] // 1000 + 1) * 1000, spot.recv[-1] + 1, 1000)
            log_mid = np.log(pd.Series(spot.price(clocks - 1, max_age=2000), index=clocks))
            spot.volatility = log_mid.diff().pow(2).rolling(120, min_periods=60).mean().pow(0.5)
        return spot

    def price(self, at, max_age=LOOKBACK):
        if not len(self.recv):
            return np.full_like(at, np.nan, dtype=float)
        i = self.recv.searchsorted(at, side="right") - 1
        return np.where((i >= 0) & (at - self.ts[i] <= max_age), self.mid[i], np.nan)

    def impulse(self, time):
        return 10_000 * np.log(self.price(time) / self.price(time - LOOKBACK))


def reprice(mid, move, seconds, sigma):
    # A spot shock can affect only the remaining observations in the final-minute average.
    r = np.minimum(seconds, 60)
    var_time = np.maximum(seconds - 60, 0) + r**3 / (3 * 60**2)
    scale = np.hypot(sigma * np.sqrt(var_time), 0.0002)
    return ndtr(ndtri(mid.clip(0.001, 0.999)) + move * (r / 60) / scale) - mid


def triggers(market, book, spot):
    start = max(market.known_ms + 1, market.open_ms + 5_000)
    stop = market.close_ms - 5_000
    lo, hi = spot.recv.searchsorted([start, stop])
    ix = np.arange(max(1, lo), hi)
    move = ix[spot.mid[ix] != spot.mid[ix - 1]]
    # Decisions occur one millisecond after the recorded receive bucket closes.
    time = spot.recv[move] + 1

    def signal(clocks):
        idx = book.asof(clocks - 1, receipt=True)
        yes, no = book.ask[:, idx]
        mid = (yes + 1 - no) / 2
        valid = (idx >= 0) & (mid >= 0.1) & (mid <= 0.9) & (clocks < stop)
        return idx, yes + no - 1, valid, spot.impulse(clocks - 1)

    idx, spread, valid, ret = signal(time)
    side = np.where(ret > 0, 0, 1)
    aligned = np.where(side == 0, book.imbalance[idx], -book.imbalance[idx]) >= 1 / 3
    common = valid & (spread <= 0.05 + EPS)
    result = {}
    for rule, mask in (
        ("spot_jump", common & (np.abs(ret) >= 2)),
        ("spot_and_depth", common & (np.abs(ret) >= 1) & aligned),
    ):
        result[rule] = (time[mask], side[mask], book.ask[side[mask], idx[mask]])
    # Only spot innovations received since this contract quote became available enter the estimate.
    base = spot.price(book.recv[idx])
    move_since_book = np.log(spot.price(time - 1) / base)
    mids = (book.ask[0, idx] + book.bid[0, idx]) / 2
    sigma = spot.volatility.reindex(((time - 1) // 1000) * 1000).to_numpy()
    change = reprice(mids, move_since_book, (market.close_ms - time) / 1000, sigma)
    side = np.where(change > 0, 0, 1)
    mask = common & (np.abs(change) >= spread + 2 * FEE + 0.01)
    result[REPRICE] = (time[mask], side[mask], book.ask[side[mask], idx[mask]])
    # Passive orders use a new contract-book packet. A quiet spot filter and a
    # larger bid queue choose the side. Tight spreads cannot pay this target.
    qt = np.unique(book.recv[(book.recv >= start) & (book.recv < stop)]) + 1
    ix, spread, valid, ret = signal(qt)
    skew = book.imbalance[ix]
    mask = valid & (spread >= 0.07 - EPS) & (np.abs(ret) <= 0.5) & (np.abs(skew) >= 1 / 3)
    s = np.where(skew[mask] > 0, 0, 1)
    b = book.bid[s, ix[mask]]
    a = book.ask[s, ix[mask]]
    buy = np.ceil((b + 0.01 - EPS) * 100) / 100
    sell = np.floor((a - 0.01 + EPS) * 100) / 100
    net_ok = sell - buy >= 2 * FEE + 0.01 - EPS
    result[MAKER] = (qt[mask][net_ok], s[net_ok], buy[net_ok], sell[net_ok])
    return result


def liquidate(book, side, when, close):
    # Retry an aggressive one-lot sale after a missing or undersized bid. The
    # fallback is recorded as inventory held to settlement and blocks re-entry.
    for at in range(when, min(when + 2001, close), 100):
        ix = book.ts.searchsorted(at, side="right") - 1
        if ix >= 0 and at - book.ts[ix] <= MAX_AGE and np.isfinite(book.bid[side, ix]):
            return at, book.bid[side, ix], "sold"
    return close, np.nan, "settlement"


def sell_decision(observed, side, entry, acknowledged, deadline):
    # Only react to book updates received after the entry acknowledgement.
    lo, hi = observed.recv.searchsorted([acknowledged, deadline])
    hits = np.flatnonzero(
        (observed.bid[side, lo:hi] >= entry + 2 * FEE + 0.01 - EPS)
        & (observed.recv[lo:hi] - observed.ts[lo:hi] <= MAX_AGE)
    )
    return min(deadline, int(observed.recv[lo + hits[0]]) + 1) if len(hits) else deadline


def taker_replay(market, book, signals, hold, latency, observed=None):
    times, sides, limits = signals
    arrivals = times + latency
    indices = book.asof(arrivals)
    px = book.ask[sides, indices]
    result = []
    busy = 0
    for i in range(len(times)):
        t, side = int(times[i]), sides[i]
        if t < busy:
            continue
        arrive = int(arrivals[i])
        busy = arrive + latency
        if indices[i] < 0 or not px[i] <= limits[i] + EPS:
            result.append((t, side, np.nan, np.nan, np.nan, np.nan, "miss"))
            continue
        # Acknowledgement also takes latency. Schedule the sell only after it is known.
        deadline = max(t + hold, busy)
        sell_at = (
            sell_decision(observed, side, px[i], busy, deadline)
            if observed is not None
            else deadline
        )
        end, exit_px, why = liquidate(book, side, sell_at + latency, market.close_ms)
        result.append((t, side, arrive, px[i], end, exit_px, why))
        busy = end + latency
    return result


def maker_replay(market, book, signals, latency):
    times, sides, buys, sells = signals
    busy = 0
    result = []
    for t, side, buy, sell in zip(times, sides, buys, sells, strict=True):
        t = int(t)
        if t < busy:
            continue
        entry_at = t + latency
        cancel_at = entry_at + 250
        busy = cancel_at + latency
        miss = (t, side, np.nan, np.nan, np.nan, np.nan, "miss")
        ix = book.ts.searchsorted(entry_at, side="right") - 1
        if (
            ix < 0
            or entry_at - book.ts[ix] > MAX_AGE
            or not np.isfinite(book.ask[side, ix])
            or book.ask[side, ix] <= buy + EPS
        ):
            result.append(miss)
            continue
        lo, hi = book.ts.searchsorted([entry_at + 1, cancel_at])
        through = np.flatnonzero(book.ask[side, lo:hi] < buy - EPS)
        if not len(through):
            result.append(miss)
            continue
        entry_ix = lo + through[0]
        filled = int(book.ts[entry_ix])
        # The entry fill becomes knowable only after its confirming book is
        # received. Price both passive fills at the posted limit.
        sell_at = int(book.recv[entry_ix]) + latency
        cancel_sell = t + 650
        end = None
        if sell_at < cancel_sell:
            ix = book.ts.searchsorted(sell_at, side="right") - 1
            if sell_at - book.ts[ix] <= MAX_AGE and book.bid[side, ix] >= sell - EPS:
                end, exit_px = sell_at, book.bid[side, ix]
            else:
                lo, hi = book.ts.searchsorted([sell_at + 1, cancel_sell])
                hits = np.flatnonzero(book.bid[side, lo:hi] > sell + EPS)
                if len(hits):
                    end, exit_px = int(book.ts[lo + hits[0]]), sell
        if end is None:
            # Cancel the working sale, allow a return acknowledgement, then send
            # a marketable sale. This prevents overlapping sells on the same lot.
            end, exit_px, why = liquidate(
                book, side, max(cancel_sell + 2 * latency, sell_at), market.close_ms
            )
        else:
            why = "target"
        busy = max(end + latency, cancel_sell + latency)
        result.append((t, side, filled, buy, end, exit_px, why))
    return result


def prepare(root):
    markets = attach_recorded_results(market_windows(recorded_markets(root)), root)
    quotes = load_books([root], markets.ticker)
    books = {s: Book.from_frame(g) for s, g in quotes.groupby("ticker", sort=False)}
    tape = pd.read_parquet(
        root / "cb_ticker.parquet", columns=["product", "recv", "ts", "bid", "ask"]
    )
    spots = {name.split("-")[0]: Spot.from_frame(g) for name, g in tape.groupby("product")}
    packets = quotes.drop_duplicates(["ticker", "recv"]).sort_values("recv")
    intervals = packets.groupby("ticker", sort=False).recv.diff()
    coverage = {
        "markets": len(markets),
        "quoted": len(books),
        "packets": len(quotes),
        "median_packet_interval_ms": intervals.median(),
        "median_book_lag_ms": (quotes.recv - quotes.ts).median(),
        "first_recv_ms": int(quotes.recv.min()),
        "last_recv_ms": int(quotes.recv.max()),
    }
    return markets, books, spots, coverage


def run(capture, settings):
    markets, books, spots, _ = capture
    parts = []
    for m in markets.itertuples():
        if m.ticker not in books or m.asset not in spots:
            continue
        book = books[m.ticker]
        events = triggers(m, book, spots[m.asset])
        venue = book.venue()
        for rule, hold, latency in settings:
            if rule == MAKER:
                orders = maker_replay(m, venue, events[rule], latency)
            else:
                orders = taker_replay(
                    m, venue, events[rule], hold, latency, book if rule == REPRICE else None
                )
            if not orders:
                continue
            d = pd.DataFrame(
                orders,
                columns=["decision_ms", "side", "entry_ms", "entry", "exit_ms", "exit", "status"],
            )
            d["ticker"], d["asset"], d["result"] = m.ticker, m.asset, m.result
            parts.append(d.assign(rule=rule, hold_ms=hold, latency_ms=latency))
    if not parts:
        raise ValueError("No attempts on this recording")
    d = pd.concat(parts, ignore_index=True)
    fill = d.entry.notna()
    settled = d.status.eq("settlement")
    payout = np.where(d.side.eq(0), d.result.eq("yes"), d.result.eq("no")).astype(float)
    d["proceeds"] = d.exit.where(
        ~settled, pd.Series(payout, index=d.index).where(d.result.isin(["yes", "no"]))
    )
    d["gross"] = (d.proceeds - d.entry).where(fill, 0)
    d["fees"] = (fill.astype(int) + d.exit.notna().astype(int)) * FEE
    d["net"] = d.gross - d.fees
    d["worst_net"] = d.net.fillna(-d.entry - d.fees)
    return d


def summary(g):
    fills = g.loc[g.entry.notna()]
    fast = fills.loc[fills.exit.notna() & (fills.exit_ms - fills.decision_ms).lt(1000)]
    return {
        "attempts": len(g),
        "fills": len(fills),
        "traded_contracts": fills.ticker.nunique(),
        "round_trips": int(fills.exit.notna().sum()),
        "under_1s_round_trips": len(fast),
        "under_1s_net": fast.net.sum(),
        "settlement_fallbacks": int(fills.status.eq("settlement").sum()),
        "unresolved": int(fills.net.isna().sum()),
        "gross_scored": g.gross.sum(),
        "fees": g.fees.sum(),
        "net_scored": g.net.sum(),
        "net_lower": g.worst_net.sum(),
        "net_per_fill_lower": g.worst_net.sum() / len(fills) if len(fills) else np.nan,
    }


def table(d):
    return pd.DataFrame(
        [
            {**dict(zip(["rule", "hold_ms", "latency_ms"], key, strict=True)), **summary(g)}
            for key, g in d.groupby(["rule", "hold_ms", "latency_ms"])
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    grid = [(r, h, TICK_DELAY) for r in TAKER_RULES for h in HORIZONS]
    maker = (MAKER, 0, TICK_DELAY)
    dev = prepare(args.development)
    research_rule = (REPRICE, 750, TICK_DELAY)
    training = run(dev, [*grid, maker, research_rule])
    development = table(training)
    eligible = development.loc[
        development.rule.isin(TAKER_RULES)
        & development.fills.ge(30)
        & development.traded_contracts.ge(10)
    ]
    if eligible.empty:
        raise ValueError("Insufficient development fills to select a taker policy")
    winner = eligible.sort_values(["net_per_fill_lower", "net_lower"], ascending=False).iloc[0]
    rule, hold = str(winner.rule), int(winner.hold_ms)
    dev_coverage = dev[3]
    del dev
    test = prepare(args.evaluation)
    if dev_coverage["last_recv_ms"] >= test[3]["first_recv_ms"]:
        raise ValueError("Development and evaluation must be chronological and disjoint")
    frozen = [(rule, hold, lag) for lag in (75, TICK_DELAY, 150)]
    selective = [(REPRICE, 750, lag) for lag in (75, TICK_DELAY, 150)]
    evaluation = run(test, [*frozen, maker, *selective])
    scores = table(evaluation)
    args.output.mkdir(parents=True)
    training.to_parquet(args.output / "development_orders.parquet", index=False)
    evaluation.to_parquet(args.output / "evaluation_orders.parquet", index=False)
    development.to_csv(args.output / "development.csv", index=False)
    scores.to_csv(args.output / "evaluation.csv", index=False)
    config = {
        "selected_rule": rule,
        "selected_hold_ms": hold,
        "primary_latency_ms": TICK_DELAY,
        "fee_per_leg": FEE,
        "development": str(args.development),
        "evaluation": str(args.evaluation),
        "development_coverage": dev_coverage,
        "evaluation_coverage": test[3],
    }
    (args.output / "protocol.json").write_text(json.dumps(config, indent=2) + "\n")
    print(development.round(4).to_string(index=False))
    print(scores.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
