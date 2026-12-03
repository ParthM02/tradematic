"""Run an explicitly selected strategy against Webull using the recorder's feed."""

import heapq
import itertools
import logging
import os
import queue
import signal
import threading
import time
import uuid
from datetime import UTC, datetime

from .paper_lock import runner_lock
from .paper_strategy import PaperEngine, initial_state
from .reconcile_webull import SnapshotError

log = logging.getLogger("recorder.live")
REFRESH = 8
SIGNAL_FRESHNESS = 2


class LiveEngine(PaperEngine):
    """Reuse the script evaluator and feed handling without simulated execution."""

    def __init__(self, pending, inhibited):
        super().__init__(initial_state(), None)
        self.ledger_online = False
        self.pending = pending
        self.inhibited = inhibited
        self.blocked_tickers = set()

    def check_day(self, now):
        # The coordinator owns the persisted Webull equity baseline and latch.
        pass

    def place(self, ticker, market, action, now):
        if self.inhibited.is_set() or ticker in self.blocked_tickers:
            return
        self.inhibited.set()
        self.pending.put_nowait((ticker, market["close"], action, min(now, market["quote_at"])))

    def available_cash(self):
        return self.state["cash"]

    def equity(self):
        return self.state["equity"]

    def load_projection(self, generation, artifact, orders, buying_power, equity, blocked_tickers):
        if self.generation != generation:
            self.set_strategy(artifact, None, generation)
        self.state.update(orders=orders, cash=buying_power, equity=equity)
        self.blocked_tickers = blocked_tickers
        self.allowed = True


def run(events, lost, stop, interval, pinned_version, lock_path):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s UTC %(name)s %(levelname)s %(message)s"
    )
    logging.Formatter.converter = time.gmtime
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "frontend.settings")
    import django
    from django.db import connection

    django.setup()
    if connection.vendor != "postgresql":
        log.error("Live strategies require Neon/PostgreSQL.")
        return
    try:
        with runner_lock(lock_path):
            consume(events, lost, stop, interval, pinned_version)
    except BlockingIOError:
        log.error("Another live worker holds the local recorder lock.")


def consume(events, lost, stop, interval, pinned_version):
    pending = queue.Queue(maxsize=1)
    reports = queue.Queue()
    inhibited = threading.Event()
    inhibited.set()
    feed_ready = threading.Event()
    engine = LiveEngine(pending, inhibited)
    coordinator = threading.Thread(
        target=coordinate,
        args=(pending, reports, stop, lost, feed_ready, interval, pinned_version),
        name="live-broker-http",
        daemon=True,
    )
    coordinator.start()
    reordered = []
    sequence = itertools.count()
    while not stop.is_set():
        try:
            projection = reports.get_nowait()
        except queue.Empty:
            pass
        else:
            if projection is None:
                engine.pause()
                inhibited.set()
            elif not lost.is_set():
                engine.load_projection(*projection)
                inhibited.clear()
        try:
            event = events.get(timeout=0.05)
            if not lost.is_set():
                heapq.heappush(reordered, (event[4], next(sequence), event))
                if len(reordered) > 10_000:
                    lost.set()
        except queue.Empty:
            pass
        if lost.is_set():
            engine.pause()
            feed_ready.clear()
            reordered.clear()
        while reordered and not lost.is_set() and reordered[0][0] <= time.time_ns() - 100_000_000:
            received, _, event = heapq.heappop(reordered)
            stream, _, kind, *_ = event
            if time.time_ns() - received > 2_000_000_000 and kind not in {"market", "notice"}:
                if engine.allowed:
                    log.error("Live feed fell behind; new orders blocked until restart.")
                    lost.set()
                continue
            if stream == "webull" and kind in {"disconnected", "stalled", "fatal"}:
                feed_ready.clear()
                engine.pause()
                inhibited.set()
                if kind != "disconnected":
                    event = (*event[:2], "disconnected", *event[3:])
            try:
                engine.process(*event)
                if stream == "webull" and kind == "event-quote":
                    ticker = event[3].get("basic", {}).get("symbol")
                    if engine.markets.get(ticker, {}).get("quote_at") == received / 1e9:
                        feed_ready.set()
            except (AttributeError, ValueError, TypeError, KeyError, ArithmeticError):
                log.error(
                    "Live feed invalid or interrupted (%s/%s); new orders blocked.", stream, kind
                )
                lost.set()
        if not coordinator.is_alive():
            log.error("Live broker coordinator stopped; new orders blocked.")
            return
    coordinator.join(timeout=4)


def coordinate(pending, reports, stop, lost, feed_ready, interval, pinned_version):
    from django.db import connection

    from .live_broker import WebullBroker, amount
    from .live_store import LiveStore
    from .reconcile_webull import refresh_requested_observation

    store = LiveStore(uuid.UUID(pinned_version) if pinned_version else None)
    broker = None
    generation, artifact = None, None
    next_poll = next_refresh = next_settlement = 0.0
    next_fee_check = 0.0
    last_reason = None
    current = None
    projection = None
    blocked = set()

    def report(status, reason=""):
        nonlocal last_reason
        if reason != last_reason:
            log.info("Live runner %s%s", status, f" ({reason})" if reason else "")
            last_reason = reason
        store.report(status, reason, generation)

    def still_current(item):
        return (
            not stop.is_set()
            and not lost.is_set()
            and feed_ready.is_set()
            and 0 <= time.time() - item[3] <= SIGNAL_FRESHNESS
            and item[1] > time.time()
        )

    try:
        while not stop.is_set():
            try:
                if broker is None:
                    broker = WebullBroker()
                    store.bind(broker.account)
                if time.monotonic() >= min(next_poll, next_refresh):
                    reports.put(None)
                    current = None
                    blocked.clear()
                    store.heartbeat()
                    refresh_requested_observation(broker)
                    if time.monotonic() >= next_poll:
                        generation, artifact = store.assignment()
                        next_poll = time.monotonic() + interval
                    now = datetime.now(UTC)
                    observed = {}
                    for index, order in enumerate(store.orders_to_reconcile()):
                        if index and stop.wait(1.05):
                            return
                        observed[order.client_id] = broker.order(order)
                    settlement_due = time.monotonic() >= next_settlement
                    settlements = []
                    if settlement_due:
                        try:
                            # Cash credits feed the dashboard. Positions, balances and exact
                            # order details are checked separately before new submissions.
                            settlements = list(broker.settlements(now))
                        except SnapshotError as exc:
                            log.warning("Webull settlement credits will be retried (%s)", exc)
                    store.record_broker_state(observed, settlements)
                    if settlement_due:
                        tickers = store.unresolved_settlement_tickers(now)
                        if tickers:
                            try:
                                store.record_market_results(
                                    list(broker.market_results(tickers, now))
                                )
                            except SnapshotError as exc:
                                log.warning("Live market results will be retried (%s)", exc)
                        next_settlement = time.monotonic() + 60
                    if len(observed) <= 1 and time.monotonic() >= next_fee_check:
                        order = store.order_needing_fees(now)
                        if order:
                            try:
                                fees = broker.order_fees(order)
                            except SnapshotError as exc:
                                log.info(
                                    "Live order fees pending for %s (%s)", order.client_id, exc
                                )
                                fees = None
                            store.record_fees(order, fees)
                        next_fee_check = time.monotonic() + REFRESH
                    if artifact:
                        balances = broker.balances()
                        positions = broker.positions()
                        orders, buying_power, exposure = store.projection(
                            broker.open_orders(), positions, balances, now
                        )
                        risk = artifact["strategy"].get("risk", {})
                        equity = (
                            amount(balances["net_liquidation"])
                            if balances["net_liquidation"] is not None
                            else buying_power + amount(balances["market_value"])
                        )
                        halted = store.mark_risk(equity, risk.get("max_daily_loss"))
                        if halted:
                            report("paused", "daily_loss_or_missing_risk_marks")
                        elif lost.is_set() or not feed_ready.is_set():
                            report("paused", "feed_lost" if lost.is_set() else "waiting_for_feed")
                        else:
                            report("active")
                            current = generation, artifact, buying_power, exposure
                            projection = generation, artifact, orders, buying_power, equity
                            reports.put((*projection, frozenset()))
                    else:
                        report(
                            "paused",
                            "pinned_version_not_requested"
                            if generation is None
                            else "no_matching_live_request",
                        )
                    next_refresh = time.monotonic() + REFRESH

                try:
                    item = pending.get(timeout=0.25)
                except queue.Empty:
                    continue
                if current is None:
                    continue
                if still_current(item):
                    order = store.intent(
                        current[0], item, current[1], current[2], current[3], still_current
                    )
                    if order is not None:
                        if not still_current(item):
                            store.abandon_unsent(order)
                        else:
                            status = broker.submit(order)
                            log.info(
                                "Live order submission %s HTTP %s",
                                order.client_id,
                                status.get("http_status"),
                            )
                            # Intent remains unresolved until exact-client-ID reconciliation.
                        next_refresh = 0.0
                        continue
                    blocked.add(item[0])
                reports.put((*projection, frozenset(blocked)))
            except Exception as exc:  # noqa: BLE001 - don't include Webull request or database details.
                current = None
                reports.put(None)
                connection.close()
                reason = str(exc) if isinstance(exc, SnapshotError) else type(exc).__name__
                try:
                    report("needs_review", reason)
                except Exception:  # noqa: BLE001 - Neon may be unreachable.
                    connection.close()
                    log.warning("Live orders blocked; could not report status (%s)", reason)
                next_poll = next_refresh = 0.0
                if stop.wait(5):
                    break
    finally:
        try:
            store.release()
        except Exception:  # noqa: BLE001
            log.warning("Live lease will expire after shutdown.")
        connection.close()
