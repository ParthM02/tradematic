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


def run(events, lost, stop, interval=900, capital="10000", lock_path=None):
    from backend.recorder.paper_lock import runner_lock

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
    loss_reported = False
    offline_at = None
    failure_reason = "Paper feed handoff failed; inspect recorder logs."
    reordered = []
    sequence = itertools.count()
    catching_up = True
    skipped_startup = 0

    def recover_settlements():
        while not stop.wait(30):
            current = engine
            if not current or not current.ledger_online or lost.is_set():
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
        if time.monotonic() >= next_poll:
            next_poll = time.monotonic() + interval
            try:
                state = store.load()
                if engine is None:
                    engine = PaperEngine(state, store.commit)
                else:
                    engine.state = state
                if offline_at is not None and not lost.is_set():
                    # Fresh quotes and indicator warm-up are required after a database outage.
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
                        {"reason": "database_unavailable", "start": offline_at},
                        None,
                        None,
                    )
                    offline_at = None
                with transaction.atomic():
                    assignment = Assignment.objects.select_for_update().filter(pk=1).first()
                    generation = assignment.generation if assignment else 0
                    version = (
                        assignment.requested_version if assignment and assignment.enabled else None
                    )
                    artifact, status, reason = None, "paused", "No strategy requested."
                    if lost.is_set():
                        status, reason = (
                            "error",
                            failure_reason,
                        )
                        version = None
                    elif assignment and assignment.enabled:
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
        try:
            event = events.get(timeout=min(0.05, max(0.01, next_poll - time.monotonic())))
            heapq.heappush(reordered, (event[4], next(sequence), event))
            if len(reordered) > 10000:
                failure_reason = "Paper event reorder buffer filled; review and restart the worker."
                log.error("%s", failure_reason)
                lost.set()
                reordered.clear()
        except queue.Empty:
            pass
        while reordered and reordered[0][0] <= time.time_ns() - 100000000:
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
                log.error("%s", failure_reason)
                lost.set()
                break
            try:
                engine.process(*event)
            except (DatabaseError, AssignmentChanged, LedgerChanged) as exc:
                engine.pause()
                engine.ledger_online = False
                connection.close()
                if isinstance(exc, (AssignmentChanged, LedgerChanged)):
                    next_poll = time.monotonic()
                else:
                    offline_at = offline_at or time.time()
            except Exception as exc:  # noqa: BLE001 - any uncertain ledger/feed state pauses paper execution.
                engine.pause()
                engine.ledger_online = False
                failure_reason = processing_error(exc)
                log.error("%s Stream: %s; event: %s.", failure_reason, event[0], event[2])
                lost.set()
                connection.close()
