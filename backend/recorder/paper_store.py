"""Transactional persistence for paper state and its audit events."""

import json
import logging
import time
import uuid
from collections import deque
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation

from django.db import OperationalError, connection, transaction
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
            try:
                return self._commit_postgres(state, kind, now, data, version_id, generation)
            except OperationalError as exc:
                sqlstate = getattr(exc.__cause__, "sqlstate", None)
                if connection.in_atomic_block or (sqlstate and not sqlstate.startswith("08")):
                    raise
                expires_at = (
                    min(now + 2, data.get("close", float("inf"))) if kind == "order" else now + 2
                )
                needs_fresh_tick = kind in ("order", "fill")
                if needs_fresh_tick and time.time() >= expires_at:
                    raise
                # Keep the original revision. If the first statement committed before
                # the socket failed, the replay writes zero rows and forces a reload.
                connection.close()
                connection.ensure_connection()
                if needs_fresh_tick and time.time() >= expires_at:
                    raise
                log.info("Retrying paper ledger %s once after a connection error", kind)
                return self._commit_postgres(state, kind, now, data, version_id, generation)
        with transaction.atomic():
            if kind == "order":
                assignment = Assignment.objects.select_for_update().filter(pk=1).first()
                if (
                    not assignment
                    or not assignment.enabled
                    or assignment.mode != "paper"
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
        if self.revision is None:
            raise LedgerChanged("Paper ledger changed; reload before continuing.")
        assignment_version_id = version_id
        order_id = data.get("order_id")
        if order_id:
            order = next(
                (item for item in state.get("orders", []) if item.get("id") == order_id), None
            )
            if order:
                version_id = order.get("version_id")
        if kind == "settlement":
            version_id = None
        statement = """
            WITH locked_assignment AS (
                SELECT enabled, generation, requested_version_id, mode
                FROM tradematic_assignment WHERE id = 1 AND %s = 'order' FOR UPDATE
            ), updated_account AS (
                UPDATE tradematic_paper_account
                SET state = %s::jsonb, revision = revision + 1, updated_at = %s
                WHERE id = 1 AND revision = %s AND (
                    %s <> 'order' OR EXISTS (
                        SELECT 1 FROM locked_assignment
                        WHERE enabled AND mode = 'paper' AND generation = %s AND requested_version_id = %s::uuid
                    )
                )
                RETURNING revision
            ), inserted_event AS (
                INSERT INTO tradematic_paper_events
                    (id, strategy_version_id, kind, event_at, data, created_at)
                SELECT %s::uuid, %s::uuid, %s, %s, %s::jsonb, %s
                FROM updated_account RETURNING id
            )
            SELECT (SELECT revision FROM updated_account),
                   (%s <> 'order' OR EXISTS (
                       SELECT 1 FROM locked_assignment
                       WHERE enabled AND mode = 'paper' AND generation = %s AND requested_version_id = %s::uuid
                   )), (SELECT count(*) FROM inserted_event)
        """
        updated_at = timezone.now()
        # PostgreSQL commits the whole statement atomically in autocommit mode.
        # Both fencing failures condition the update and insert on zero rows.
        with connection.cursor() as cursor:
            cursor.execute(
                statement,
                [
                    kind,
                    json.dumps(state),
                    updated_at,
                    self.revision,
                    kind,
                    generation,
                    assignment_version_id,
                    str(uuid.uuid4()),
                    version_id,
                    kind,
                    datetime.fromtimestamp(now, UTC),
                    json.dumps(data),
                    updated_at,
                    kind,
                    generation,
                    assignment_version_id,
                ],
            )
            revision, assignment_matches, events_written = cursor.fetchone()
            if not assignment_matches:
                raise AssignmentChanged("Strategy assignment changed; paper execution paused.")
            if revision is None or events_written != 1:
                raise LedgerChanged("Paper ledger changed; reload before continuing.")
        self.revision = revision
