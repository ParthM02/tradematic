"""Chronological, fully collateralized prediction-market replay."""

import heapq
import itertools
from collections import defaultdict
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, Decimal

import numpy as np

from frontend.strategy_runtime import evaluate_validated
from frontend.tick_history import TickHistory, TickSeries


@dataclass
class Market:
    ticker: str
    asset: str
    open_ms: int
    close_ms: int
    known_ms: int
    strike: float
    outcome: str
    times: np.ndarray
    yes: np.ndarray
    no: np.ndarray
    yes_size: np.ndarray
    no_size: np.ndarray
    valid: np.ndarray
    history: TickHistory
    quote_index: int = -1
    pending: list = field(default_factory=list)
    positions: dict = field(default_factory=lambda: {"yes": 0, "no": 0})
    side_cost: dict = field(default_factory=lambda: {"yes": 0.0, "no": 0.0})
    cost: float = 0.0
    marks: dict = field(default_factory=lambda: {"yes": 0.0, "no": 0.0})
    order_count: int = 0
    executions: list = field(default_factory=list)
    liquidity: dict = field(default_factory=dict)
    displayed: dict = field(default_factory=dict)


def simulate(
    artifact,
    markets,
    spot_data,
    start_ms,
    end_ms,
    capital,
    fee_cents,
    *,
    book_age_ms=2000,
    spot_age_ms=10000,
    latency_ms=0,
    settlement_delay_ms=0,
    universe=None,
    fee_model="fixed",
):
    strategy = artifact["strategy"]
    risk = strategy.get("risk", {})
    cash = float(capital)
    reserved = 0.0
    exposure = 0.0
    marked = 0.0
    peak = float(capital)
    drawdown = 0.0
    daily_start = float(capital)
    day = start_ms // 86400000
    halted = False
    fills = wins = skips = settled_fills = 0
    rejected = 0
    expired = 0
    states = {}
    active = defaultdict(dict)
    asset_spot = {}
    siblings = defaultdict(list)
    queue = []
    sequence = itertools.count()
    points = [{"time": start_ms // 1000, "equity": round(capital, 2)}]

    bucket = []
    bucket_minute = None

    def flush_bucket():
        if not bucket:
            return
        candidates = {
            0,
            len(bucket) - 1,
            min(range(len(bucket)), key=lambda i: bucket[i]["equity"]),
            max(range(len(bucket)), key=lambda i: bucket[i]["equity"]),
        }
        points.extend(bucket[i] for i in sorted(candidates))
        bucket.clear()

    def event(time, priority, kind, payload):
        heapq.heappush(queue, (int(time), priority, next(sequence), kind, payload))

    def equity():
        return cash + marked

    def record(now):
        nonlocal peak, drawdown, bucket_minute
        value = equity()
        peak = max(peak, value)
        if peak > 0:
            drawdown = max(drawdown, (peak - value) / peak * 100)
        minute = now // 60000
        if bucket_minute is not None and minute != bucket_minute:
            flush_bucket()
        bucket_minute = minute
        bucket.append({"time": now / 1000, "equity": round(value, 2)})

    def reset_day(now):
        nonlocal day, daily_start, halted
        current = now // 86400000
        if current != day:
            day = current
            daily_start = equity()
            halted = False

    def cap_hit():
        nonlocal halted
        limit = risk.get("max_daily_loss")
        if limit is not None and daily_start - equity() >= limit:
            halted = True
        return halted

    def fee(m, price, qty):
        if fee_model == "fixed":
            return fee_cents / 100 * qty
        p = Decimal(str(price))
        if fee_model == "kalshi":
            cost = p * qty
            total = ((cost + Decimal("0.07") * qty * p * (1 - p)) * 10000).to_integral_value(
                rounding=ROUND_CEILING
            ) / 10000
            return float(total - cost)
        rate = (
            Decimal("0.05")
            if m.asset == "BTC" and strategy["contract_duration"] == "15m"
            else Decimal("0.01")
        )
        return float((qty * rate * p * (1 - p)).quantize(Decimal("0.00001")))

    def place(m, action, now):
        nonlocal reserved, rejected
        if cap_hit() or m.order_count >= risk.get("max_orders_per_contract", 1000000000):
            rejected += 1
            return
        quantity = action["quantity"]
        reserve = (action.get("limit_price", 1.0) * quantity) + fee(m, 0.5, quantity)
        if (
            reserve > cash - reserved + 1e-9
            or exposure + reserved + reserve > risk.get("max_exposure", float("inf")) + 1e-9
        ):
            rejected += 1
            return
        order = {
            **action,
            "reserve": reserve,
            "resting": False,
            "active": False,
            "attempted": False,
            "id": next(sequence),
        }
        reserved += reserve
        m.order_count += 1
        m.pending.append(order)
        event(now + latency_ms, 3, "arrival", (m, order))

    def execute(m, order, now, at_arrival):
        nonlocal cash, reserved, exposure, marked, fills
        qi = m.quote_index
        if qi < 0 or not m.valid[qi] or now - m.times[qi] > book_age_ms:
            if at_arrival and order["order_type"] == "market":
                reserved -= order["reserve"]
                m.pending.remove(order)
            elif at_arrival:
                order["resting"] = True
            return
        ask = Decimal(1) - Decimal(str(m.no[qi] if order["side"] == "yes" else m.yes[qi]))
        limit = Decimal(str(order.get("limit_price", 1)))
        # A resting order only fills on strict trade-through; equality cannot establish queue priority.
        crosses = order["order_type"] == "market" or (
            ask < limit if order["resting"] else ask <= limit
        )
        size = m.liquidity.get(order["side"], 0)
        if crosses and np.isfinite(size) and size >= order["quantity"]:
            qty = order["quantity"]
            charge = float(ask) * qty + fee(m, float(ask), qty)
            m.liquidity[order["side"]] -= qty
            reserved -= order["reserve"]
            cash -= charge
            exposure += charge
            m.cost += charge
            m.side_cost[order["side"]] += charge
            m.positions[order["side"]] += qty
            m.executions.append((order["side"], qty, charge))
            marked += m.marks[order["side"]] * qty
            fills += 1
            m.pending.remove(order)
        elif at_arrival and order["order_type"] == "market":
            reserved -= order["reserve"]
            m.pending.remove(order)
        elif at_arrival:
            order["resting"] = True

    def check(m, now):
        spot = asset_spot[m.asset]
        si = spot["index"]
        qi = m.quote_index
        if (
            now < m.known_ms
            or si < 0
            or not spot["valid"][si]
            or qi < 0
            or not m.valid[qi]
            or now - m.times[qi] > book_age_ms
            or now - spot["times"][si] > spot_age_ms
        ):
            return
        mid = spot["bid"][si] / 2 + spot["ask"][si] / 2
        if strategy["contract_duration"] == "hourly":
            choices = [other for other in siblings[(m.asset, m.open_ms)] if other[2] <= now]
            if not choices:
                return
            index = min(range(len(choices)), key=lambda i: abs(choices[i][1] - mid))
            if m.ticker not in [item[0] for item in choices[max(0, index - 2) : index + 3]]:
                return
        m.history.spot_index = si
        m.history.quote_index = qi
        yes, no = float(m.yes[qi]), float(m.no[qi])
        yask = float(Decimal(1) - Decimal(str(no)))
        nask = float(Decimal(1) - Decimal(str(yes)))
        snap = {
            "time": now / 1000,
            "elapsed": (now - m.open_ms) / 1000,
            "remaining": (m.close_ms - now) / 1000,
            "spot.bid": float(spot["bid"][si]),
            "spot.ask": float(spot["ask"][si]),
            "spot.mid": float(mid),
            "strike": m.strike,
            "yes.bid": yes,
            "no.bid": no,
            "yes.ask": yask,
            "no.ask": nask,
            "yes.spread": float(Decimal(str(yask)) - Decimal(str(yes))),
            "no.spread": float(Decimal(str(nask)) - Decimal(str(no))),
            "orders.open": len(m.pending),
            "orders.submitted": m.order_count,
            "portfolio.equity": equity(),
            "portfolio.cash": cash - reserved,
        }
        for side in ("yes", "no"):
            qty = m.positions[side]
            cost = m.side_cost[side]
            snap[f"position.{side}_qty"] = qty
            snap[f"position.{side}_avg"] = cost / qty if qty else None
            snap[f"position.{side}_pnl"] = m.marks[side] * qty - cost
        for action in evaluate_validated(artifact, snap, m.history, outstanding=bool(m.pending)):
            place(m, action, now)

    for asset, (st, sb, sa) in spot_data.items():
        valid = np.isfinite(sb) & np.isfinite(sa) & (sb > 0) & (sa >= sb)
        bid, ask = np.where(valid, sb, np.nan), np.where(valid, sa, np.nan)
        series = TickSeries(st, {"spot.bid": bid, "spot.ask": ask, "spot.mid": bid / 2 + ask / 2})
        index = int(np.searchsorted(st, start_ms, side="left")) - 1
        asset_spot[asset] = {
            "times": st,
            "bid": sb,
            "ask": sa,
            "valid": valid,
            "series": series,
            "index": index,
        }
        if index + 1 < len(st) and st[index + 1] < end_ms:
            event(st[index + 1], 2, "spot", (asset, index + 1))
    if universe is not None:
        for row in universe.itertuples():
            asset = next(
                (
                    a
                    for a in strategy["assets"]
                    if row.ticker.startswith(
                        f"KX{a}{'15M' if strategy['contract_duration'] == '15m' else 'D'}-"
                    )
                ),
                None,
            )
            if asset is not None:
                siblings[(asset, int(row.open_ms))].append(
                    (row.ticker, float(row.strike), int(max(row.recv, row.strike_known_ms)))
                )
    for row, book in markets:
        asset = next(
            a
            for a in strategy["assets"]
            if row.ticker.startswith(
                f"KX{a}{'15M' if strategy['contract_duration'] == '15m' else 'D'}-"
            )
        )
        book = book[(book.recv >= row.open_ms) & (book.recv < row.close_ms)]
        if book.empty:
            continue
        ts = book.recv.to_numpy(dtype="int64")
        yes = book.yes_bid.to_numpy(dtype=float)
        no = book.no_bid.to_numpy(dtype=float)
        valid = (
            np.isfinite(yes)
            & np.isfinite(no)
            & (yes >= 0)
            & (yes <= 1)
            & (no >= 0)
            & (no <= 1)
            & (yes + no <= 1 + 1e-12)
        )
        y = np.where(valid, yes, np.nan)
        n = np.where(valid, no, np.nan)
        ya = np.round(1 - n, 10)
        na = np.round(1 - y, 10)
        spread = np.round(ya - y, 10)
        quotes = TickSeries(
            ts,
            {
                "yes.bid": y,
                "no.bid": n,
                "yes.ask": ya,
                "no.ask": na,
                "yes.spread": spread,
                "no.spread": spread,
            },
        )
        m = Market(
            row.ticker,
            asset,
            int(row.open_ms),
            int(row.close_ms),
            int(max(row.recv, row.strike_known_ms)),
            float(row.strike),
            row.result,
            ts,
            yes,
            no,
            book.yes_bid_sz.to_numpy(dtype=float),
            book.no_bid_sz.to_numpy(dtype=float),
            valid,
            TickHistory(asset_spot[asset]["series"], quotes),
        )
        states[m.ticker] = m
        if universe is None:
            siblings[(asset, m.open_ms)].append((m.ticker, m.strike, m.known_ms))
        event(m.open_ms, 0, "open", m)
        event(m.close_ms, 0, "close", m)
        event(ts[0], 1, "book", (m, 0))
    for group in siblings.values():
        group.sort(key=lambda item: item[1])
    while queue:
        now, _, _, kind, data = heapq.heappop(queue)
        if now > end_ms:
            break
        reset_day(now)
        if kind == "open":
            active[data.asset][data.ticker] = data
        elif kind == "close":
            m = data
            for order in m.pending:
                reserved -= order["reserve"]
                expired += order["order_type"] == "limit"
            m.pending.clear()
            active[m.asset].pop(m.ticker, None)
            event(now + settlement_delay_ms, 0, "settle", m)
        elif kind == "settle":
            m = data
            marked -= sum(m.positions[side] * m.marks[side] for side in ("yes", "no"))
            payout = m.positions[m.outcome]
            cash += payout
            exposure -= m.cost
            wins += sum(
                (qty if side == m.outcome else 0) > cost for side, qty, cost in m.executions
            )
            settled_fills += len(m.executions)
            record(now)
            cap_hit()
        elif kind == "spot":
            asset, i = data
            spot = asset_spot[asset]
            spot["index"] = i
            if i + 1 < len(spot["times"]) and spot["times"][i + 1] < end_ms:
                event(spot["times"][i + 1], 2, "spot", (asset, i + 1))
            cap_hit()
            for m in active[asset].values():
                check(m, now)
        elif kind == "book":
            m, i = data
            if i + 1 < len(m.times):
                event(m.times[i + 1], 1, "book", (m, i + 1))
            if now >= m.close_ms:
                continue
            m.quote_index = i
            if not m.valid[i]:
                skips += 1
                for order in list(m.pending):
                    if order["active"] and order["order_type"] == "market":
                        reserved -= order["reserve"]
                        m.pending.remove(order)
                continue
            for side, price in (("yes", float(m.yes[i])), ("no", float(m.no[i]))):
                marked += (price - m.marks[side]) * m.positions[side]
                m.marks[side] = price
            for side, price, size in (
                ("yes", m.no[i], m.no_size[i]),
                ("no", m.yes[i], m.yes_size[i]),
            ):
                if not np.isfinite(size) or size < 0:
                    m.liquidity[side] = 0.0
                    m.displayed.pop(side, None)
                    continue
                previous = m.displayed.get(side)
                if previous is not None and previous[0] == price:
                    # An unchanged snapshot does not prove consumed liquidity returned.
                    m.liquidity[side] = min(
                        size, m.liquidity.get(side, 0) + max(0.0, size - previous[1])
                    )
                else:
                    m.liquidity[side] = size
                m.displayed[side] = (price, size)
            for order in list(m.pending):
                if order["active"]:
                    execute(m, order, now, not order["attempted"])
                    order["attempted"] = True
            record(now)
            cap_hit()
            check(m, now)
        else:
            m, order = data
            if order in m.pending and now < m.close_ms:
                order["active"] = True
                if order["order_type"] == "limit":
                    qi = m.quote_index
                    if qi < 0 or not m.valid[qi] or now - m.times[qi] > book_age_ms:
                        order["resting"] = True
                    else:
                        bid = m.no[qi] if order["side"] == "yes" else m.yes[qi]
                        order["resting"] = Decimal(1) - Decimal(str(bid)) > Decimal(
                            str(order["limit_price"])
                        )
    flush_bucket()
    return {
        "points": points,
        "return_pct": (equity() / capital - 1) * 100,
        "trades": fills,
        "drawdown": drawdown,
        "win_rate": (100 * wins / settled_fills if settled_fills else None),
        "detail": f"{fills} fills, {fills - settled_fills} awaiting settlement, {expired} expired limit orders, {rejected} orders rejected by cash or risk limits, {skips} invalid book updates",
        "assumptions": f"Recorded ticks in receive-time order. Cash is reserved for outstanding orders and positions are marked to recorded bids; stale marks retain their last observed bid. Orders reach the next book update after configured latency. Resting limits fill only when the ask moves strictly through the limit; unchanged displayed liquidity is not replenished after simulated fills. Actual queue position and hidden liquidity are not observable. Settlement is assumed {settlement_delay_ms / 1000:g} seconds after contract close; until then positions retain their last observed mark and proceeds cannot be spent. Actual settlement timing may differ. The chart retains each minute's first, last, high and low equity; drawdown is calculated on updates.",
    }
