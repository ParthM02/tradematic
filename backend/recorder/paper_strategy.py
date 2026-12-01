"""Paper-only tick strategy processing. No broker order API is used."""

import copy
import math
import uuid
from collections import Counter, deque
from datetime import datetime
from decimal import Decimal

from frontend.strategy_runtime import evaluate_validated

USD = Decimal("0.01")
WINDOW = 86400
MAX_HISTORY_SAMPLES = 200000


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def timestamp(value):
    try:
        parsed = datetime.fromisoformat(value)
        return parsed.timestamp() if parsed.tzinfo is not None else None
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None


def quote(data):
    try:
        y, n = data["yes_bids"][0], data["no_bids"][0]
        ybid, nbid = number(y["price"]), number(n["price"])
        ysize, nsize = number(y["size"]), number(n["size"])
    except (KeyError, IndexError, TypeError):
        return None
    if any(x is None for x in (ybid, nbid, ysize, nsize)) or not (
        0 <= ybid <= 1 and 0 <= nbid <= 1 and ybid + nbid <= 1 + 1e-12 and ysize >= 0 and nsize >= 0
    ):
        return None
    return {
        "yes.bid": ybid,
        "no.bid": nbid,
        "yes.ask": float(Decimal(1) - Decimal(str(nbid))),
        "no.ask": float(Decimal(1) - Decimal(str(ybid))),
        "yes.size": nsize,
        "no.size": ysize,
    }


class History:
    """Bounded 24-hour receive-time samples, separated by input feed."""

    def __init__(self, spot=None):
        self.spot = spot if spot is not None else deque()
        self.book = deque()

    def append(self, kind, now, values, window):
        data = self.spot if kind == "spot" else self.book
        if not window:
            data.clear()
            return
        data.append((now, values))
        while len(data) > 1 and data[1][0] <= now - window:
            data.popleft()
        if len(data) > MAX_HISTORY_SAMPLES:
            raise ValueError("Paper indicator history capacity exceeded.")

    def _indicator(self, op, expression, window, now, current):
        # Reuse the script evaluator's reference implementation on the appropriate
        # feed, including its missing-minute and indicator warm-up semantics.
        from frontend.strategy_runtime import derived_value, indicator_value

        def find_feed(node):
            if node["op"] == "field":
                return "spot" if node["name"].startswith("spot.") else "book"
            if node["op"] == "literal":
                return None
            return find_feed(node["left"]) or find_feed(node["right"])

        samples = self.spot if find_feed(expression) == "spot" else self.book
        if op == "percent_change":
            # Histories are ordered; locate the last observation at or before the
            # lookback boundary without rebuilding the entire tick history.
            boundary = now - window
            lo, hi = 0, len(samples)
            while lo < hi:
                mid = (lo + hi) // 2
                if samples[mid][0] <= boundary:
                    lo = mid + 1
                else:
                    hi = mid
            for index in range(lo - 1, -1, -1):
                earlier = derived_value(expression, samples[index][1])
                if earlier is not None:
                    return None if earlier == 0 else (current / earlier - 1) * 100
            return None
        if op in ("ema", "rsi", "bb_upper", "bb_lower", "volatility") and (
            not samples or int(samples[-1][0] // 60) != int(now // 60)
        ):
            return None
        return indicator_value(op, expression, window, now, current, samples)

    def indicator(self, op, field, window, now, current):
        return self._indicator(op, {"op": "field", "name": field}, window, now, current)

    def indicator_expression(self, op, expression, window, now, current):
        return self._indicator(op, expression, window, now, current)


def initial_state(capital="10000"):
    return {
        "schema": 1,
        "capital": capital,
        "cash": capital,
        "orders": [],
        "day": None,
        "daily_start": None,
        "daily_halted": False,
    }


class PaperEngine:
    """Evaluate received ticks and maintain a persisted, fully collateralized paper ledger."""

    def __init__(self, state, persist):
        if not isinstance(state, dict) or state.get("schema") != 1:
            raise ValueError("Unsupported paper ledger state.")
        self.state = copy.deepcopy(state)
        self.persist = persist
        self.artifact = None
        self.version_id = None
        self.generation = None
        self.allowed = False
        self.ledger_online = True
        self.markets = {}
        self.strategy_markets = {}
        self.spot = {}
        self.spot_history = {asset: deque() for asset in ("BTC", "ETH", "SOL")}
        self.history = {}
        self.last_time = 0
        self.history_window = 0
        self.entry_counts = Counter()

    def set_strategy(self, artifact, version_id, generation):
        self.artifact, self.version_id, self.generation = artifact, version_id, generation
        self.allowed = artifact is not None
        self.strategy_markets = {}
        for ticker, market in self.markets.items():
            self.track_strategy_market(ticker, market)
        stack = [artifact] if artifact else []
        windows = []
        while stack:
            value = stack.pop()
            if isinstance(value, dict):
                if "window_seconds" in value:
                    windows.append(value["window_seconds"])
                stack.extend(value.values())
            elif isinstance(value, list):
                stack.extend(value)
        self.history_window = min(max(windows, default=0), WINDOW)

    def track_strategy_market(self, ticker, market):
        if self.artifact is None:
            return
        strategy = self.artifact["strategy"]
        duration = 900 if strategy["contract_duration"] == "15m" else 3600
        asset = market["asset"]
        if asset in strategy["assets"] and market["close"] - market["open"] == duration:
            self.strategy_markets.setdefault(asset, {})[ticker] = market

    def pause(self):
        self.allowed = False

    def commit(self, state, kind, now, data):
        self.persist(state, kind, now, data, self.version_id, self.generation)
        self.state = state

    def equity(self):
        value = Decimal(self.state["cash"])
        for order in self.state["orders"]:
            if order["status"] == "filled":
                market = self.markets.get(order["ticker"], {})
                last = market.get("marks", {}).get(order["side"] + ".bid")
                mark = Decimal(str(last)) if last is not None else Decimal(order["last_mark"])
                value += mark * order["quantity"]
        return value

    def available_cash(self):
        reserved = sum(
            (Decimal(o["reserved"]) for o in self.state["orders"] if o["status"] == "pending"),
            Decimal(0),
        )
        return Decimal(self.state["cash"]) - reserved

    def check_day(self, now):
        day = int(now // 86400)
        if self.state["day"] != day:
            new = copy.deepcopy(self.state)
            new.update(day=day, daily_start=str(self.equity()), daily_halted=False)
            self.commit(new, "risk_day", now, {"day": day})
        limit = (self.artifact or {}).get("strategy", {}).get("risk", {}).get("max_daily_loss")
        if (
            limit is not None
            and not self.state["daily_halted"]
            and Decimal(self.state["daily_start"]) - self.equity() >= Decimal(str(limit))
        ):
            new = copy.deepcopy(self.state)
            new["daily_halted"] = True
            self.commit(new, "daily_loss", now, {"day": day})

    def process(self, stream, src, kind, data, recv_ns):
        now = recv_ns / 1e9
        if now < self.last_time:
            self.pause()
            raise ValueError("Out-of-order feed update; paper execution paused.")
        self.last_time = now
        if self.ledger_online:
            self.check_day(now)
            self.expire_orders(now)
        if stream == "coinbase" and kind == "disconnected":
            self.spot.clear()
            for history in self.spot_history.values():
                history.clear()
            return
        if stream == "webull" and kind == "notice":
            # Type 1001 reports feed counters. A zero drop count is informational.
            # Unknown or malformed notices remain a safety stop.
            drop = data.get("drop") if isinstance(data, dict) else None
            notice_type = data.get("type") if isinstance(data, dict) else None
            if str(notice_type) == "1001" and not isinstance(drop, bool) and drop in (0, "0"):
                return
            self.pause()
            for market in self.markets.values():
                market.pop("quote", None)
            for history in self.history.values():
                history.book.clear()
            raise ValueError(
                "Webull reported drops or an unrecognized notice; paper execution paused."
            )
        if stream == "webull" and kind == "disconnected":
            for market in self.markets.values():
                market.pop("quote", None)
            for history in self.history.values():
                history.book.clear()
            return
        if stream == "markets" and kind == "market":
            ticker = data.get("ticker", "")
            opened, closes, strike = (
                timestamp(data.get("open_time")),
                timestamp(data.get("close_time")),
                number(data.get("floor_strike")),
            )
            if (
                not isinstance(ticker, str)
                or opened is None
                or closes is None
                or strike is None
                or strike <= 0
            ):
                self.entry_counts["invalid_market_metadata"] += 1
                return
            asset = next((a for a in ("BTC", "ETH", "SOL") if ticker.startswith(f"KX{a}")), None)
            if asset is None:
                return
            previous = self.markets.get(ticker)
            if previous and (
                previous["strike"] != strike
                or previous["open"] != opened
                or previous["close"] != closes
            ):
                self.pause()
                raise ValueError("Contract metadata changed; paper execution paused.")
            self.markets.setdefault(ticker, {}).update(
                asset=asset, open=opened, close=closes, strike=strike
            )
            if previous is None:
                self.track_strategy_market(ticker, self.markets[ticker])
            self.history.setdefault(ticker, History(self.spot_history[asset]))
        elif stream == "coinbase" and kind == "ticker":
            product = data.get("product_id", "")
            asset = (
                product.removesuffix("-USD")
                if isinstance(product, str) and product.endswith("-USD")
                else ""
            )
            bid, ask = number(data.get("best_bid")), number(data.get("best_ask"))
            if asset not in ("BTC", "ETH", "SOL"):
                return
            if bid is None or ask is None or bid <= 0 or ask < bid:
                self.spot.pop(asset, None)
                return
            values = {"spot.bid": bid, "spot.ask": ask, "spot.mid": bid / 2 + ask / 2}
            self.spot[asset] = (now, values)
            History(self.spot_history[asset]).append("spot", now, values, self.history_window)
            if self.allowed:
                for ticker, market in self.strategy_markets.get(asset, {}).items():
                    if market["open"] <= now < market["close"]:
                        self.evaluate(ticker, now)
        elif stream == "webull" and kind == "event-quote":
            ticker = data.get("basic", {}).get("symbol") if isinstance(data, dict) else None
            market = self.markets.get(ticker)
            if not market:
                self.entry_counts["quote_without_market"] += 1
                return
            if now >= market["close"]:
                return
            book = quote(data)
            if book is None:
                self.entry_counts["invalid_book"] += 1
                market.pop("quote", None)
                return
            book["yes.spread"] = book["yes.ask"] - book["yes.bid"]
            book["no.spread"] = book["no.ask"] - book["no.bid"]
            previous = market.get("displayed", {})
            available = market.get("available", {})
            displayed = {}
            for side in ("yes", "no"):
                ask, size = book[side + ".ask"], book[side + ".size"]
                old = previous.get(side)
                if old is not None and old[0] == ask:
                    book[side + ".size"] = min(size, available.get(side, 0) + max(0, size - old[1]))
                displayed[side] = (ask, size)
            market.update(
                quote=book,
                quote_at=now,
                marks=book.copy(),
                displayed=displayed,
                available={side: book[side + ".size"] for side in ("yes", "no")},
            )
            self.history[ticker].append("book", now, book, self.history_window)
            if self.ledger_online:
                self.check_day(now)
                self.fill_orders(ticker, now)
            if self.allowed:
                self.evaluate(ticker, now)
        elif stream == "settlements" and kind == "settlement":
            if self.ledger_online:
                self.check_day(now)
                self.settle(data, now)
        elif stream == "settlements" and kind == "settlement_timeout":
            tickers = set(data.get("tickers", []))
            if any(
                o["ticker"] in tickers and o["status"] == "filled" for o in self.state["orders"]
            ):
                self.pause()
                raise ValueError("Paper settlement unavailable; review required.")

    def expire_orders(self, now):
        expired = [
            o["id"] for o in self.state["orders"] if o["status"] == "pending" and now >= o["close"]
        ]
        if expired:
            new = copy.deepcopy(self.state)
            for order in new["orders"]:
                if order["id"] in expired:
                    order["status"] = "expired"
            self.commit(new, "expired", now, {"order_ids": expired})

    def evaluate(self, ticker, now):
        if not self.allowed or self.artifact is None:
            return
        market = self.markets[ticker]
        strategy = self.artifact["strategy"]
        duration = 900 if strategy["contract_duration"] == "15m" else 3600
        if (
            market["asset"] not in strategy["assets"]
            or market["close"] - market["open"] != duration
            or not market["open"] <= now < market["close"]
        ):
            self.entry_counts["market_outside_strategy_scope"] += 1
            return
        book, spot = market.get("quote"), self.spot.get(market["asset"])
        if not book or not 0 <= now - market["quote_at"] <= 2:
            self.entry_counts["missing_or_stale_book"] += 1
            return
        if not spot or not 0 <= now - spot[0] <= 10:
            self.entry_counts["missing_or_stale_spot"] += 1
            return
        for order in self.state["orders"]:
            if order["status"] == "filled":
                held = self.markets.get(order["ticker"], {})
                if not held.get("quote") or not 0 <= now - held.get("quote_at", 0) <= 2:
                    self.entry_counts["stale_position_mark"] += 1
                    return  # Exposure and equity cannot be established from a stale mark.
        if duration == 3600:
            siblings = sorted(
                (m["strike"], t)
                for t, m in self.markets.items()
                if m["asset"] == market["asset"]
                and m["open"] == market["open"]
                and m["close"] == market["close"]
            )
            nearest = min(
                range(len(siblings)), key=lambda i: abs(siblings[i][0] - spot[1]["spot.mid"])
            )
            if ticker not in {t for _, t in siblings[max(0, nearest - 2) : nearest + 3]}:
                return
        self.check_day(now)
        orders = [o for o in self.state["orders"] if o["ticker"] == ticker]
        submissions = sum(not o.get("position_only", False) for o in orders)
        pending = [o for o in orders if o["status"] == "pending"]
        if (
            self.state["daily_halted"]
            or submissions >= strategy.get("risk", {}).get("max_orders_per_contract", 1000000000)
            or (pending and not strategy["pyramiding"])
        ):
            self.entry_counts["risk_or_order_limit"] += 1
            return
        positions = {
            side: [o for o in orders if o["status"] == "filled" and o["side"] == side]
            for side in ("yes", "no")
        }
        snap = {
            "time": now,
            "elapsed": now - market["open"],
            "remaining": market["close"] - now,
            "strike": market["strike"],
            **spot[1],
            **book,
            "orders.open": len(pending),
            "orders.submitted": submissions,
            "portfolio.equity": float(self.equity()),
            "portfolio.cash": float(self.available_cash()),
        }
        for side in ("yes", "no"):
            qty = sum(o["quantity"] for o in positions[side])
            cost = sum((Decimal(o["cost"]) for o in positions[side]), Decimal(0))
            snap[f"position.{side}_qty"] = float(qty) if isinstance(qty, Decimal) else qty
            snap[f"position.{side}_avg"] = float(cost / qty) if qty else None
            snap[f"position.{side}_pnl"] = float(Decimal(str(book[side + ".bid"])) * qty - cost)
        actions = evaluate_validated(
            self.artifact, snap, self.history[ticker], outstanding=bool(pending)
        )
        if not actions:
            self.entry_counts["no_signal"] += 1
        for action in actions:
            self.entry_counts["signal"] += 1
            self.place(ticker, market, action, now)

    def place(self, ticker, market, action, now):
        risk = self.artifact["strategy"].get("risk", {})
        if self.state["daily_halted"] or sum(
            o["ticker"] == ticker for o in self.state["orders"]
        ) >= risk.get("max_orders_per_contract", 1000000000):
            return
        qty = action["quantity"]
        reserved = Decimal(str(action.get("limit_price", 1))) * qty + USD * qty
        existing_reserved = sum(
            (Decimal(o["reserved"]) for o in self.state["orders"] if o["status"] == "pending"),
            Decimal(0),
        )
        exposure = existing_reserved + sum(
            (Decimal(o["cost"]) for o in self.state["orders"] if o["status"] == "filled"),
            Decimal(0),
        )
        if reserved > Decimal(
            self.state["cash"]
        ) - existing_reserved or exposure + reserved > Decimal(
            str(risk.get("max_exposure", "Infinity"))
        ):
            self.entry_counts["cash_or_exposure_limit"] += 1
            return
        order = {
            "id": str(uuid.uuid4()),
            "ticker": ticker,
            "side": action["side"],
            "quantity": qty,
            "type": action["order_type"],
            "limit": action.get("limit_price"),
            "status": "pending",
            "reserved": str(reserved),
            "close": market["close"],
            "resting": action["order_type"] == "limit"
            and market["quote"][action["side"] + ".ask"] > action["limit_price"],
            "version_id": self.version_id,
            "submitted_at": now,
        }
        new = copy.deepcopy(self.state)
        new["orders"].append(order)
        self.commit(new, "order", now, order)
        self.entry_counts["order_saved"] += 1

    def fill_orders(self, ticker, now):
        market = self.markets[ticker]
        book = market["quote"]
        for order in list(self.state["orders"]):
            if (
                order["ticker"] != ticker
                or order["status"] != "pending"
                or now <= order["submitted_at"]
            ):
                continue
            if now >= order["close"]:
                new = copy.deepcopy(self.state)
                next(o for o in new["orders"] if o["id"] == order["id"])["status"] = "expired"
                self.commit(new, "expired", now, {"order_id": order["id"]})
                continue
            ask, size = book[order["side"] + ".ask"], book[order["side"] + ".size"]
            crosses = order["type"] == "market" or (
                ask < order["limit"] if order["resting"] else ask <= order["limit"]
            )
            if crosses and size >= order["quantity"]:
                cost = Decimal(str(ask)) * order["quantity"] + USD * order["quantity"]
                new = copy.deepcopy(self.state)
                filled = next(o for o in new["orders"] if o["id"] == order["id"])
                filled.update(
                    status="filled",
                    cost=str(cost),
                    last_mark=str(book[order["side"] + ".bid"]),
                    filled_at=now,
                    fill_price=ask,
                )
                new["cash"] = str(Decimal(new["cash"]) - cost)
                self.commit(
                    new,
                    "fill",
                    now,
                    {"order_id": order["id"], "price": ask, "quantity": order["quantity"]},
                )
                book[order["side"] + ".size"] -= order["quantity"]
                market["available"][order["side"]] = book[order["side"] + ".size"]
                self.check_day(now)
            elif order["type"] == "market":
                new = copy.deepcopy(self.state)
                next(o for o in new["orders"] if o["id"] == order["id"])["status"] = "unfilled"
                self.commit(new, "unfilled", now, {"order_id": order["id"]})
            elif not order["resting"]:
                new = copy.deepcopy(self.state)
                next(o for o in new["orders"] if o["id"] == order["id"])["resting"] = True
                self.commit(new, "resting", now, {"order_id": order["id"]})

    def settle(self, data, now, *, update_risk=True):
        ticker, outcome = data.get("ticker"), data.get("result")
        if outcome not in ("yes", "no"):
            return
        affected = [
            o
            for o in self.state["orders"]
            if o["ticker"] == ticker and o["status"] in ("pending", "filled")
        ]
        if not affected:
            return
        new = copy.deepcopy(self.state)
        payout = Decimal(0)
        for order in new["orders"]:
            if order["ticker"] != ticker:
                continue
            if order["status"] == "pending":
                order["status"] = "expired"
            elif order["status"] == "filled":
                payout += order["quantity"] if order["side"] == outcome else 0
                order["status"] = "settled"
                order["outcome"] = outcome
        new["cash"] = str(Decimal(new["cash"]) + payout)
        self.commit(
            new, "settlement", now, {"ticker": ticker, "outcome": outcome, "payout": str(payout)}
        )
        if update_risk:
            self.check_day(now)
