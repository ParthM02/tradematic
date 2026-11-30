"""Transactional persistence for paper state and its audit events."""

import json
import logging
import time
import uuid
from collections import deque
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation

from django.db import connection, transaction
from django.utils import timezone

from frontend.models import Assignment, PaperAccount, PaperEvent

from .paper_strategy import initial_state

log = logging.getLogger("recorder.paper")


class AssignmentChanged(ValueError):
    pass


class LedgerChanged(ValueError):
    pass


class PaperStore:
    def __init__(self, starting_equity):
        try:
            amount = Decimal(str(starting_equity))
        except InvalidOperation as exc:
            raise ValueError("Invalid paper starting equity.") from exc
        if not amount.is_finite() or not Decimal(1) <= amount <= Decimal(10000000):
            raise ValueError("Paper starting equity must be between 1 and 10,000,000 USD.")
        self.starting_equity = str(amount)
        self.revision = None
        self.commit_timings = deque()

    def load(self):
        with transaction.atomic():
            account, _ = PaperAccount.objects.get_or_create(
                pk=1, defaults={"state": initial_state(self.starting_equity)}
            )
            account = PaperAccount.objects.select_for_update().get(pk=account.pk)
            state = account.state
            if not isinstance(state, dict) or state.get("schema") != 1:
                raise ValueError("Paper ledger needs review.")
            revision = account.revision
        self.revision = revision
        return state

    def commit(self, state, kind, now, data, version_id, generation):
        started = time.monotonic()
        try:
            return self._commit(state, kind, now, data, version_id, generation)
        finally:
            elapsed = time.monotonic() - started
            self.commit_timings.append((time.monotonic(), kind, elapsed))
            while self.commit_timings and self.commit_timings[0][0] < time.monotonic() - 30:
                self.commit_timings.popleft()
            if elapsed >= 0.5:
                log.warning("Paper ledger %s took %.2f seconds", kind, elapsed)

    def _commit(self, state, kind, now, data, version_id, generation):
        if connection.vendor == "postgresql":
            return self._commit_postgres(state, kind, now, data, version_id, generation)
        with transaction.atomic():
            if kind == "order":
                assignment = Assignment.objects.select_for_update().filter(pk=1).first()
                if (
                    not assignment
                    or not assignment.enabled
                    or assignment.generation != generation
                    or str(assignment.requested_version_id) != str(version_id)
                ):
                    raise AssignmentChanged("Strategy assignment changed; paper execution paused.")
            account = PaperAccount.objects.select_for_update().get(pk=1)
            if self.revision is None or account.revision != self.revision:
                raise LedgerChanged("Paper ledger changed; reload before continuing.")
            order_id = data.get("order_id")
            if order_id:
                order = next(
                    (item for item in state.get("orders", []) if item.get("id") == order_id), None
                )
                if order:
                    version_id = order.get("version_id")
            if kind == "settlement":
                version_id = None  # One settlement may cover orders from several versions.
            account.state = state
            account.revision += 1
            account.save(update_fields=["state", "revision", "updated_at"])
            PaperEvent.objects.create(
                strategy_version_id=version_id,
                kind=kind,
                event_at=datetime.fromtimestamp(now, UTC),
                data=data,
            )
            revision = account.revision
        self.revision = revision

    def _commit_postgres(self, state, kind, now, data, version_id, generation):
        """Persist a fenced ledger update and event in one PostgreSQL round trip."""
        self._write_postgres([(state, kind, now, data)], version_id, generation)

    def commit_batch(self, changes, version_id, generation):
        started = time.monotonic()
        try:
            try:
                self._write_postgres(changes, version_id, generation)
            except AssignmentChanged:
                # Keep fills, expirations and risk updates for existing orders.
                # Only new orders depend on the old assignment still being active.
                prefix = []
                for change in changes:
                    if change[1] == "order":
                        break
                    prefix.append(change)
                if prefix:
                    self._write_postgres(prefix, version_id, generation)
                raise
            return changes[-1][0]
        finally:
            elapsed = time.monotonic() - started
            self.commit_timings.append((time.monotonic(), "tick_batch", elapsed))
            while self.commit_timings and self.commit_timings[0][0] < time.monotonic() - 30:
                self.commit_timings.popleft()
            if elapsed >= 0.5:
                log.warning(
                    "Paper ledger batch of %d events took %.2f seconds", len(changes), elapsed
                )

    def _write_postgres(self, changes, version_id, generation):
        if self.revision is None:
            raise LedgerChanged("Paper ledger changed; reload before continuing.")
        rows = []
        for state, kind, now, data in changes:
            event_version = version_id
            order_id = data.get("order_id")
            if order_id:
                order = next((item for item in state["orders"] if item.get("id") == order_id), None)
                if order:
                    event_version = order.get("version_id")
            if kind == "settlement":
                event_version = None
            rows.append(
                {
                    "id": str(uuid.uuid4()),
                    "strategy_version_id": event_version,
                    "kind": kind,
                    "event_at": datetime.fromtimestamp(now, UTC).isoformat(),
                    "data": data,
                }
            )
        has_order = any(row["kind"] == "order" for row in rows)
        statement = """
            WITH locked_assignment AS (
                SELECT enabled, generation, requested_version_id
                FROM tradematic_assignment WHERE id = 1 AND %s FOR UPDATE
            ), updated_account AS (
                UPDATE tradematic_paper_account
                SET state = %s::jsonb, revision = revision + %s, updated_at = %s
                WHERE id = 1 AND revision = %s AND (
                    NOT %s OR EXISTS (
                        SELECT 1 FROM locked_assignment
                        WHERE enabled AND generation = %s AND requested_version_id = %s::uuid
                    )
                )
                RETURNING revision
            ), inserted_event AS (
                INSERT INTO tradematic_paper_events
                    (id, strategy_version_id, kind, event_at, data, created_at)
                SELECT event.id, event.strategy_version_id, event.kind, event.event_at, event.data, %s
                FROM updated_account CROSS JOIN jsonb_to_recordset(%s::jsonb) AS event(
                    id uuid, strategy_version_id uuid, kind text, event_at timestamptz, data jsonb
                )
                RETURNING id
            )
            SELECT (SELECT revision FROM updated_account),
                   (NOT %s OR EXISTS (
                       SELECT 1 FROM locked_assignment
                       WHERE enabled AND generation = %s AND requested_version_id = %s::uuid
                   )), (SELECT count(*) FROM inserted_event)
        """
        updated_at = timezone.now()
        # PostgreSQL commits the whole statement atomically in autocommit mode.
        # Both fencing failures condition the update and insert on zero rows.
        with connection.cursor() as cursor:
            cursor.execute(
                statement,
                [
                    has_order,
                    json.dumps(changes[-1][0]),
                    len(rows),
                    updated_at,
                    self.revision,
                    has_order,
                    generation,
                    version_id,
                    updated_at,
                    json.dumps(rows),
                    has_order,
                    generation,
                    version_id,
                ],
            )
            revision, assignment_matches, events_written = cursor.fetchone()
            if not assignment_matches:
                raise AssignmentChanged("Strategy assignment changed; paper execution paused.")
            if revision is None or events_written != len(rows):
                raise LedgerChanged("Paper ledger changed; reload before continuing.")
        self.revision = revision
