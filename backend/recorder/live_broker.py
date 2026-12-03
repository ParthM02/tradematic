"""Webull HTTP adapter. Only submit() sends a trading request."""

import logging
import re
import time
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from functools import partial

from .config import from_env
from .probe_webull import response_body
from .reconcile_webull import SnapshotError, account_id, balance, pages, read, rows

log = logging.getLogger("recorder.live")

TERMINAL = {"FILLED", "CANCELED", "CANCELLED", "FAILED", "REJECTED", "EXPIRED"}
WORKING = {"PENDING", "SUBMITTED", "ACCEPTED", "PARTIALLY_FILLED", "PARTIAL_FILLED", "WORKING"}
TICKER = re.compile(r"[A-Z0-9.-]{1,96}")


def amount(value, *, positive=False):
    try:
        parsed = Decimal(str(value))
        if not parsed.is_finite() or parsed < 0 or positive and not parsed:
            raise ValueError
        return parsed
    except (InvalidOperation, ValueError):
        raise SnapshotError("invalid_broker_amount") from None


def side_and_ticker(row):
    ticker = row.get("symbol")
    side = str(row.get("event_outcome", "")).lower()
    if not isinstance(ticker, str) or not TICKER.fullmatch(ticker) or side not in {"yes", "no"}:
        raise SnapshotError("invalid_broker_contract")
    return ticker, side


def matching(value, client_id):
    if isinstance(value, dict):
        if value.get("client_order_id") == client_id and "status" in value:
            yield value
        for item in value.values():
            yield from matching(item, client_id)
    elif isinstance(value, list):
        for item in value:
            yield from matching(item, client_id)


def order_observation(row, order):
    status = str(row.get("status", "")).upper()
    if status not in TERMINAL | WORKING or side_and_ticker(row) != (order.ticker, order.side):
        raise SnapshotError("unrecognized_order_details")
    total = amount(row.get("total_quantity", row.get("quantity")), positive=True)
    filled = amount(row.get("filled_quantity") or "0")
    if (
        total != order.quantity
        or filled < order.filled_quantity
        or filled > total
        or (status == "FILLED") != (filled == total)
    ):
        raise SnapshotError("inconsistent_cumulative_fill")
    price = amount(row.get("filled_price")) if filled else None
    if price is not None and price > 1:
        raise SnapshotError("invalid_broker_fill_price")
    broker_id = row.get("order_id")
    if not isinstance(broker_id, str) or not 0 < len(broker_id) <= 96:
        raise SnapshotError("missing_broker_order_id")
    if order.broker_order_id and order.broker_order_id != broker_id:
        raise SnapshotError("broker_order_id_changed")
    return status, broker_id, filled, price


def collected_fees(row):
    commission, fees = row.get("commission"), row.get("fees")
    if not isinstance(commission, dict) or not isinstance(fees, list):
        raise SnapshotError("missing_broker_fee_breakdown")
    total = amount(commission.get("actual_commission"))
    for fee in fees:
        if not isinstance(fee, dict):
            raise SnapshotError("invalid_broker_fee_breakdown")
        total += amount(fee.get("actual_value"))
    return total


def order_payload(order):
    payload = {
        "combo_type": "NORMAL",
        "client_order_id": order.client_id,
        "symbol": order.ticker,
        "instrument_type": "EVENT",
        "market": "US",
        "order_type": "LIMIT",
        "quantity": str(order.quantity),
        "side": "BUY",
        "entrust_type": "QTY",
        "event_outcome": order.side,
    }
    if order.limit_price is None:
        payload.update(event_trade_mode="TRADE_IN_CONTRACT", time_in_force="FOK")
    else:
        payload.update(limit_price=format(order.limit_price, "f"), time_in_force="GTC")
    return payload


class WebullBroker:
    def __init__(self):
        from webull.core.client import ApiClient
        from webull.data.data_client import DataClient
        from webull.trade.trade_client import TradeClient

        cfg = from_env()
        if not cfg.webull_enabled or cfg.webull_region != "us" or cfg.webull_env != "prod":
            raise SnapshotError("production_event_account_required")
        logging.getLogger("webull").setLevel(logging.CRITICAL + 1)
        api = ApiClient(
            cfg.webull_app_key,
            cfg.webull_app_secret,
            "us",
            auto_retry=False,
            connect_timeout=5,
            timeout=8,
        )
        api.add_endpoint("us", cfg.webull_http_host)
        api.set_token_dir(str(cfg.token_dir))
        api.set_stream_logger(log_level=logging.CRITICAL + 1)
        self.client = TradeClient(api)
        self.instruments = DataClient(api).instrument
        self.account = account_id(
            rows(read(self.client.account_v2.get_account_list), "accounts"), None
        )

    def submit(self, order):
        return response_body(
            lambda: self.client.order_v3.place_order(self.account, [order_payload(order)])
        )[0]

    def _order_row(self, order):
        response = read(
            lambda: self.client.order_v3.get_order_detail(self.account, order.client_id)
        )
        matched = list(matching(response, order.client_id))
        if len(matched) != 1:
            raise SnapshotError("order_detail_unavailable")
        return matched[0]

    def order(self, order):
        return order_observation(self._order_row(order), order)

    def order_fees(self, order):
        row = self._order_row(order)
        status, _, filled, price = order_observation(row, order)
        if status not in TERMINAL or (filled, price) != (order.filled_quantity, order.filled_price):
            raise SnapshotError("fee_lookup_fill_mismatch")
        return collected_fees(row)

    def open_orders(self):
        return pages(
            lambda cursor: self.client.order_v3.list_order_open(
                self.account, pagination_key=cursor
            ),
            5,
            time.sleep,
        )

    def balances(self):
        response = read(lambda: self.client.account_v2.get_account_balance(self.account))
        return balance(response)

    def positions(self):
        response = read(lambda: self.client.account_v2.get_account_position(self.account))
        if isinstance(response, dict) and response.get("pagination_key"):
            raise SnapshotError("positions_incomplete")
        result = []
        for row in rows(response, "positions"):
            quantity = amount(row.get("quantity"))
            if not quantity:
                continue
            if row.get("instrument_type") != "EVENT":
                raise SnapshotError("unsupported_account_position")
            ticker, side = side_and_ticker(row)
            cost = amount(row.get("cost_price"))
            if cost > 1:
                raise SnapshotError("invalid_position_cost")
            result.append(
                {
                    "ticker": ticker,
                    "side": side,
                    "status": "filled",
                    "quantity": quantity,
                    "cost": quantity * cost,
                    "position_only": True,
                }
            )
        return result

    def market_results(self, tickers, now):
        series = defaultdict(list)
        for ticker in tickers:
            series[ticker.split("-", 1)[0]].append(ticker)
        for symbol, contracts in series.items():
            response = read(
                partial(
                    self.instruments.list_event_instruments,
                    series_symbol=symbol,
                    symbols=contracts,
                )
            )
            for row in rows(response):
                ticker = row.get("symbol")
                outcome = str(row.get("settlement_result", "")).lower()
                settled_at = row.get("settlement_time")
                if ticker not in contracts or outcome not in {"yes", "no"} or not settled_at:
                    continue
                try:
                    settled_at = datetime.fromisoformat(settled_at)
                except (ValueError, TypeError):
                    continue
                if settled_at.tzinfo is not None and settled_at <= now:
                    yield ticker, outcome, settled_at

    def settlements(self, now):
        def stamp(value):
            return value.isoformat(timespec="milliseconds").replace("+00:00", "Z")

        activities = pages(
            lambda cursor: self.client.activity.list_activities(
                self.account,
                activity_types="EC_SETTLEMENT",
                start_time=stamp(now - timedelta(days=7)),
                end_time=stamp(now),
                pagination_key=cursor,
            ),
            5,
            time.sleep,
        )
        invalid_symbols = 0
        for row in activities:
            if row.get("activity_type") != "EC_SETTLEMENT":
                continue
            activity_id, ticker = row.get("id"), row.get("symbol")
            if not isinstance(ticker, str) or not TICKER.fullmatch(ticker):
                invalid_symbols += 1
                continue
            if isinstance(activity_id, bool) or not isinstance(activity_id, (str, int)):
                raise SnapshotError("invalid_settlement_id")
            activity_id = str(activity_id)
            if not 0 < len(activity_id) <= 96 or row.get("currency") != "USD":
                raise SnapshotError("invalid_settlement_activity")
            try:
                observed = row["biz_time"]
                if isinstance(observed, str) and not observed.isdecimal():
                    occurred_at = datetime.fromisoformat(observed)
                    if occurred_at.tzinfo is None:
                        raise ValueError
                else:
                    occurred_at = datetime.fromtimestamp(int(observed) / 1000, UTC)
            except (KeyError, ValueError, TypeError, OverflowError, OSError):
                raise SnapshotError("invalid_settlement_timestamp") from None
            yield activity_id, ticker, amount(row.get("net_amount")), occurred_at
        if invalid_symbols:
            log.warning(
                "Skipped %d Webull settlement activities with invalid symbols", invalid_symbols
            )
