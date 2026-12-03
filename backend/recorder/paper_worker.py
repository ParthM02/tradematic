"""Isolated paper worker; consumes the recorder's existing feed and never calls Webull trading."""

import heapq
import itertools
import logging
import os
import queue
import re
import signal
import threading
import time
from collections import Counter, deque

from .config import DEFAULT_STRATEGY_POLL_SECONDS

log = logging.getLogger("recorder.paper")

PAPER_ERRORS = {
    "Out-of-order feed update; paper execution paused.",
    "Webull reported drops or an unrecognized notice; paper execution paused.",
    "Contract metadata changed; paper execution paused.",
    "Paper settlement unavailable; review required.",
    "Paper indicator history capacity exceeded.",
}


def processing_error(exc):
    """Report known safe messages without exposing data or database credentials."""
    message = str(exc)
    return (
        message
        if isinstance(exc, ValueError) and message in PAPER_ERRORS
        else (f"Unexpected paper processing error ({type(exc).__name__}).")
    )


def ledger_error_details(exc, stage):
    """Keep database failure diagnostics free of connection strings and query data."""
    details = {"stage": stage, "error_type": type(exc).__name__}
    sqlstate = getattr(exc.__cause__, "sqlstate", None)
    if isinstance(sqlstate, str) and re.fullmatch(r"[0-9A-Z]{5}", sqlstate):
        details["sqlstate"] = sqlstate
    return details


def consume_startup_backlog(engine, event):
    """Discard stale startup ticks only when no paper order or position can be affected."""
    if any(order.get("status") in {"pending", "filled"} for order in engine.state["orders"]):
        return False
    stream, _, kind, _, _ = event
    if (stream == "markets" and kind == "market") or (stream == "webull" and kind == "notice"):
        allowed, ledger_online = engine.allowed, engine.ledger_online
        engine.allowed = engine.ledger_online = False
        try:
            engine.process(*event)
        finally:
            engine.allowed, engine.ledger_online = allowed, ledger_online
    return True


def poll_unchanged(generation, version_id, results):
    """Check an already-loaded assignment without blocking tick processing."""
    from django.db import connection
    from django.utils import timezone

    from frontend.models import Assignment, RunnerStatus

    try:
        assignment = Assignment.objects.filter(pk=1).first()
        current_generation = assignment.generation if assignment else 0
        current_version = (
            str(assignment.requested_version_id)
            if assignment and assignment.enabled and assignment.mode == "paper" and assignment.requested_version_id
            else None
        )
        if current_generation != generation or current_version != version_id:
            results.put("changed")
            return
        updated = RunnerStatus.objects.filter(pk=1, observed_generation=generation).update(
            last_successful_poll_at=timezone.now()
        )
        results.put("unchanged" if updated else "changed")
    except Exception:  # noqa: BLE001 - database details can contain credentials.
        results.put("error")
    finally:
        connection.close()


def maintain_paused_ledger(engine, now, settlement=None):
    """Apply only outcomes that don't require a complete market feed."""
    engine.expire_orders(now)
    if settlement is not None:
        engine.settle(settlement, now, update_risk=False)


def run(events, lost, stop, interval=DEFAULT_STRATEGY_POLL_SECONDS, capital="10000", lock_path=None):
    from backend.recorder.paper_lock import runner_lock

    # Django may change the child process timezone after logging is configured.
    logging.Formatter.converter = time.gmtime
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s UTC %(name)s %(levelname)s %(message)s"
    )
    # The parent coordinates shutdown; terminal Ctrl-C targets the whole process group.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        with runner_lock(lock_path):
            _run(events, lost, stop, interval, capital)
    except (OSError, ValueError) as exc:
        log.error("Paper worker stopped during startup (%s).", type(exc).__name__)
        lost.set()


def _run(events, lost, stop, interval, capital):
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "frontend.settings")
    import django

    django.setup()
    from django.db import DatabaseError, connection, transaction
    from django.utils import timezone

    from backend.recorder.discovery import kalshi_get
    from backend.recorder.paper_store import AssignmentChanged, LedgerChanged, PaperStore
    from backend.recorder.paper_strategy import PaperEngine
    from frontend.models import Assignment, RunnerStatus
    from frontend.strategy_store import validate_version

    if connection.vendor != "postgresql":
        log.error("Paper worker requires a PostgreSQL DATABASE_URL.")
        lost.set()
        return
    store = PaperStore(capital)
    engine = None
    next_poll = 0.0
    next_entry_report = time.monotonic() + 60
    loss_reported = False
    offline_at = None
    ledger_error = None
    failure_reason = "Paper feed handoff failed; inspect recorder logs."
    reordered = []
    sequence = itertools.count()
    catching_up = True
    skipped_startup = 0
    previous_event = None
    previous_event_duration = 0.0
    event_timings = deque()
    poll_results = queue.Queue()
    poll_in_flight = False
    poll_started = 0.0
    poll_timed_out = False
    needs_reload = True
    paused_settlements = queue.Queue(maxsize=10)
    next_paused_expiry = 0.0
    paused_ledger_retry = 0.0

    def recover_settlements():
        while not stop.wait(30):
            current = engine
            if not current or not (current.ledger_online or lost.is_set()):
                continue
            due = {
                o["ticker"]
                for o in current.state["orders"]
                if o["status"] == "filled" and o["close"] <= time.time()
            }
            for ticker in sorted(due)[:10]:
                if stop.is_set() or not re.fullmatch(r"[A-Z0-9-]+", ticker):
                    continue
                try:
                    market = kalshi_get(f"/markets/{ticker}").get("market", {})
                    if market.get("ticker") == ticker and market.get("result") in ("yes", "no"):
                        if lost.is_set():
                            try:
                                paused_settlements.put_nowait(market)
                            except queue.Full:
                                break  # Remaining settlements are retried next cycle.
                        else:
                            events.put_nowait(
                                ("settlements", "kalshi", "settlement", market, time.time_ns())
                            )
                except queue.Full:
                    log.error("Paper settlement recovery queue is full.")
                    lost.set()
                    break
                except Exception:  # noqa: BLE001, S112 - retry without logging sensitive request details.
                    continue

    threading.Thread(
        target=recover_settlements, name="paper-settlement-recovery", daemon=True
    ).start()
    while not stop.is_set():
        if time.monotonic() >= next_entry_report:
            next_entry_report = time.monotonic() + 60
            if engine and engine.artifact:
                log.info(
                    "Paper entry checks: active=%s feed_lost=%s %s",
                    engine.allowed,
                    lost.is_set(),
                    dict(engine.entry_counts),
                )
            if engine:
                engine.entry_counts.clear()
        if poll_in_flight:
            if not poll_timed_out and time.monotonic() - poll_started > 10:
                engine.pause()
                engine.ledger_online = False
                offline_at = offline_at or time.time()
                needs_reload = True
                poll_timed_out = True
                log.warning(
                    "Paper assignment poll is taking over 10 seconds; paper execution paused"
                )
            try:
                poll_result = poll_results.get_nowait()
            except queue.Empty:
                pass
            else:
                poll_in_flight = False
                if poll_timed_out:
                    needs_reload = True
                    next_poll = time.monotonic()
                if poll_result == "error":
                    engine.pause()
                    engine.ledger_online = False
                    offline_at = offline_at or time.time()
                elif poll_result == "changed":
                    engine.pause()
                    needs_reload = True
                    next_poll = time.monotonic()
        if not poll_in_flight and time.monotonic() >= next_poll:
            next_poll = time.monotonic() + interval
            if engine and engine.ledger_online and not lost.is_set() and not needs_reload:
                poll_in_flight = True
                poll_started = time.monotonic()
                poll_timed_out = False
                threading.Thread(
                    target=poll_unchanged,
                    args=(engine.generation, engine.version_id, poll_results),
                    name="paper-assignment-poll",
                    daemon=True,
                ).start()
                continue
            try:
                state = store.load()
                if engine is None:
                    engine = PaperEngine(state, store.commit)
                else:
                    engine.state = state
                if offline_at is not None and not lost.is_set():
                    # Fresh quotes and indicator warm-up are required after a database outage.
                    catching_up = True
                    skipped_startup = 0
                    engine.spot.clear()
                    for market in engine.markets.values():
                        market.pop("quote", None)
                    for history in engine.history.values():
                        history.book.clear()
                    for history in engine.spot_history.values():
                        history.clear()
                    store.commit(
                        engine.state,
                        "feed_gap",
                        time.time(),
                        {
                            "reason": "database_unavailable",
                            "start": offline_at,
                            **(ledger_error or {}),
                        },
                        None,
                        None,
                    )
                    offline_at = None
                    ledger_error = None
                with transaction.atomic():
                    assignment = Assignment.objects.select_for_update().filter(pk=1).first()
                    generation = assignment.generation if assignment else 0
                    paper_requested = assignment and assignment.enabled and assignment.mode == "paper"
                    version = assignment.requested_version if paper_requested else None
                    artifact, status, reason = None, "paused", "No strategy requested."
                    if lost.is_set():
                        status, reason = (
                            "error",
                            failure_reason,
                        )
                        version = None
                    elif paper_requested:
                        try:
                            if version is None:
                                raise ValueError("Missing strategy version.")
                            artifact = validate_version(version)
                            status, reason = "loaded", "Paper simulation active; no live orders."
                        except (ValueError, TypeError, KeyError):
                            version = None
                            status, reason = "error", "Strategy validation failed."
                    engine.set_strategy(artifact, str(version.id) if version else None, generation)
                    engine.ledger_online = not lost.is_set()
                    needs_reload = False
                    RunnerStatus.objects.update_or_create(
                        pk=1,
                        defaults={
                            "observed_generation": generation,
                            "loaded_version": version,
                            "state": status,
                            "reason": reason,
                            "last_successful_poll_at": timezone.now(),
                        },
                    )
                if (
                    catching_up
                    and not lost.is_set()
                    and not any(
                        order.get("status") in {"pending", "filled"}
                        for order in engine.state["orders"]
                    )
                ):
                    # Do the initial risk-day write before consuming live ticks; a slow
                    # database round trip must not immediately age the feed backlog.
                    engine.check_day(time.time())
                connection.close()
            except Exception:  # noqa: BLE001 - protect recorder and do not log database credentials.
                needs_reload = True
                if engine:
                    engine.pause()
                    engine.ledger_online = False
                    offline_at = offline_at or time.time()
                connection.close()
        if lost.is_set() and engine:
            engine.pause()
            engine.ledger_online = False
            if not loss_reported:
                try:
                    changed = RunnerStatus.objects.filter(
                        pk=1, observed_generation=engine.generation
                    ).update(
                        state="error",
                        reason=failure_reason,
                    )
                    connection.close()
                    loss_reported = bool(changed)
                except Exception:  # noqa: BLE001 - recorder must keep running through database failure.
                    connection.close()
            now = time.monotonic()
            if now >= paused_ledger_retry:
                try:
                    settlement = paused_settlements.get_nowait()
                except queue.Empty:
                    settlement = None
                if settlement is not None or now >= next_paused_expiry:
                    next_paused_expiry = now + 30
                    try:
                        maintain_paused_ledger(engine, time.time(), settlement)
                    except (DatabaseError, LedgerChanged):
                        paused_ledger_retry = now + 30
                        needs_reload = True
                        next_poll = min(next_poll, paused_ledger_retry)
                        connection.close()
                        log.warning(
                            "Paper settlement maintenance will retry after reloading Neon state"
                        )
        if lost.is_set():
            reordered.clear()
        try:
            event = events.get(timeout=min(0.05, max(0.01, next_poll - time.monotonic())))
            if lost.is_set():
                reordered.clear()
                continue
            heapq.heappush(reordered, (event[4], next(sequence), event))
            if len(reordered) > 10000:
                failure_reason = "Paper event reorder buffer filled; review and restart the worker."
                log.error("%s", failure_reason)
                lost.set()
                reordered.clear()
        except queue.Empty:
            pass
        while reordered and not lost.is_set() and reordered[0][0] <= time.time_ns() - 100000000:
            received, _, event = heapq.heappop(reordered)
            if not engine:
                continue
            if catching_up and time.time_ns() - received <= 2000000000:
                catching_up = False
                if skipped_startup:
                    log.info(
                        "Skipped %d stale startup events; waiting for fresh market data",
                        skipped_startup,
                    )
            if catching_up:
                try:
                    if consume_startup_backlog(engine, event):
                        skipped_startup += 1
                        continue
                except Exception as exc:  # noqa: BLE001 - uncertain startup feed state is unsafe.
                    failure_reason = processing_error(exc)
                    log.error("%s Stream: %s; event: %s.", failure_reason, event[0], event[2])
                    engine.pause()
                    engine.ledger_online = False
                    lost.set()
                    connection.close()
                    break
                # Outstanding orders or positions could have been affected by the gap.
                engine.pause()
                engine.ledger_online = False
                failure_reason = (
                    "Stale startup feed with open paper orders or positions; review the ledger."
                )
                log.error("%s", failure_reason)
                lost.set()
                break
            if time.time_ns() - received > 2000000000 and (
                engine.allowed
                or any(
                    order.get("status") in {"pending", "filled"} for order in engine.state["orders"]
                )
            ):
                # Never make paper decisions using a delayed backlog as though it were live.
                engine.pause()
                engine.ledger_online = False
                failure_reason = (
                    "Paper feed backlog exceeded two seconds; review and restart the worker."
                )
                log.error(
                    "%s Event age: %.2fs; previous event: %s; processing time: %.3fs.",
                    failure_reason,
                    (time.time_ns() - received) / 1e9,
                    previous_event or "none",
                    previous_event_duration,
                )
                cutoff = time.monotonic() - 30
                recent_events = [item for item in event_timings if item[0] >= cutoff]
                recent_commits = [item for item in store.commit_timings if item[0] >= cutoff]
                log.warning(
                    "Paper last 30s: %d events (%s), %.2fs processing; %d ledger writes (%s), %.2fs waiting, max %.3fs",
                    len(recent_events),
                    dict(Counter(item[1] for item in recent_events)),
                    sum(item[2] for item in recent_events),
                    len(recent_commits),
                    dict(Counter(item[1] for item in recent_commits)),
                    sum(item[2] for item in recent_commits),
                    max((item[2] for item in recent_commits), default=0),
                )
                lost.set()
                break
            started_event = time.monotonic()
            try:
                engine.process(*event)
            except (DatabaseError, AssignmentChanged, LedgerChanged) as exc:
                engine.pause()
                engine.ledger_online = False
                connection.close()
                if isinstance(exc, (AssignmentChanged, LedgerChanged)):
                    needs_reload = True
                    next_poll = time.monotonic()
                    break
                else:
                    ledger_error = ledger_error_details(exc, "tick_ledger_write")
                    log.warning(
                        "Paper ledger write failed (%s, SQLSTATE %s); paper execution paused",
                        ledger_error["error_type"],
                        ledger_error.get("sqlstate", "unavailable"),
                    )
                    offline_at = offline_at or time.time()
            except Exception as exc:  # noqa: BLE001 - any uncertain ledger/feed state pauses paper execution.
                engine.pause()
                engine.ledger_online = False
                failure_reason = processing_error(exc)
                log.error("%s Stream: %s; event: %s.", failure_reason, event[0], event[2])
                lost.set()
                connection.close()
            finally:
                previous_event = f"{event[0]}/{event[2]}"
                previous_event_duration = time.monotonic() - started_event
                event_timings.append((time.monotonic(), previous_event, previous_event_duration))
                while event_timings and event_timings[0][0] < time.monotonic() - 30:
                    event_timings.popleft()
                if previous_event_duration >= 0.5:
                    log.warning(
                        "Paper event %s took %.2f seconds", previous_event, previous_event_duration
                    )
