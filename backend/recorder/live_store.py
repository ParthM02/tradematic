"""Neon lease, order intents, and live risk state."""

import hashlib
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from django.db import transaction
from django.db.models import F, Q
from django.db.models.functions import Now

from frontend.models import Assignment, LiveOrder, LiveRunner, LiveSettlement
from frontend.strategy_store import validate_version

from .live_broker import TERMINAL, WORKING, amount
from .reconcile_webull import SnapshotError

LEASE = timedelta(seconds=45)
RISK_GAP = timedelta(seconds=45)
# Reserve up to the payout plus ten cents per contract for an unfilled market order.
FEE_BUFFER = Decimal("0.10")


def reserve(quantity, limit):
    return quantity * ((limit if limit is not None else Decimal(1)) + FEE_BUFFER)


class LiveStore:
    def __init__(self, pinned_version):
        self.owner = uuid.uuid4()
        self.pinned_version = pinned_version
        self.account_hash = ""

    def bind(self, account_id):
        self.account_hash = hashlib.sha256(account_id.encode()).hexdigest()

    def _locked(self, *, require_owner):
        LiveRunner.objects.get_or_create(pk=1)
        row = LiveRunner.objects.annotate(db_now=Now()).select_for_update().get(pk=1)
        if row.account_hash and row.account_hash != self.account_hash:
            raise SnapshotError("live_ledger_bound_to_another_account")
        if require_owner:
            if row.owner != self.owner or not row.lease_until or row.lease_until <= row.db_now:
                raise SnapshotError("live_lease_lost")
        elif row.owner != self.owner and row.lease_until and row.lease_until > row.db_now:
            raise SnapshotError("another_live_runner_holds_lease")
        row.account_hash = self.account_hash
        return row

    @transaction.atomic
    def heartbeat(self):
        row = self._locked(require_owner=False)
        if row.owner != self.owner:
            row.status = "paused"
            row.reason = "reconciling"
            row.generation = None
        row.owner = self.owner
        row.version_id = self.pinned_version
        row.lease_until = row.db_now + LEASE
        row.save()

    @transaction.atomic
    def assignment(self):
        request = Assignment.objects.select_related("requested_version").filter(pk=1).first()
        row = self._locked(require_owner=True)
        row.last_poll_at = row.db_now
        row.save(update_fields=["last_poll_at"])
        if not request or request.mode != "live":
            return None, None
        if (
            not request.enabled
            or not request.requested_version_id
            or (self.pinned_version and request.requested_version_id != self.pinned_version)
        ):
            return request.generation, None
        return request.generation, validate_version(request.requested_version)

    @transaction.atomic
    def report(self, status, reason="", generation=None):
        row = self._locked(require_owner=True)
        row.status, row.reason = status, reason
        row.generation = generation
        row.save()

    def release(self):
        LiveRunner.objects.filter(pk=1, owner=self.owner).update(
            owner=None, lease_until=None, status="stopped", reason="", updated_at=Now()
        )

    @transaction.atomic
    def record_broker_state(self, observations, settlements):
        self._locked(require_owner=True)
        for client_id, (status, broker_id, filled, price) in observations.items():
            LiveOrder.objects.filter(pk=client_id).update(
                status=status, broker_order_id=broker_id, filled_quantity=filled, filled_price=price
            )
        for activity_id, ticker, amount_paid, occurred_at in settlements:
            row, _ = LiveSettlement.objects.get_or_create(
                pk=activity_id,
                defaults={"ticker": ticker, "amount": amount_paid, "occurred_at": occurred_at},
            )
            if (row.ticker, row.amount, row.occurred_at) != (ticker, amount_paid, occurred_at):
                raise SnapshotError("conflicting_settlement_activity")

    def unresolved_settlement_tickers(self, now):
        return list(
            LiveOrder.objects.filter(
                filled_quantity__gt=0,
                expires_at__lte=now,
                settled_at__isnull=True,
            )
            .order_by("ticker")
            .values_list("ticker", flat=True)
            .distinct()[:48]
        )

    def order_needing_fees(self, now):
        return (
            LiveOrder.objects.filter(
                settled_at__isnull=False,
                filled_quantity__gt=0,
                filled_price__isnull=False,
                broker_fees__isnull=True,
                status__in=TERMINAL,
            )
            .filter(
                Q(fees_checked_at__isnull=True) | Q(fees_checked_at__lte=now - timedelta(minutes=5))
            )
            .order_by(F("fees_checked_at").asc(nulls_first=True), "-submitted_at")
            .first()
        )

    @transaction.atomic
    def record_fees(self, order, fees):
        row = self._locked(require_owner=True)
        LiveOrder.objects.filter(
            pk=order.pk,
            broker_fees__isnull=True,
            filled_quantity=order.filled_quantity,
            filled_price=order.filled_price,
        ).update(broker_fees=fees, fees_checked_at=row.db_now)

    @transaction.atomic
    def record_market_results(self, results):
        self._locked(require_owner=True)
        for ticker, outcome, settled_at in results:
            contract_orders = LiveOrder.objects.filter(
                ticker=ticker,
                filled_quantity__gt=0,
                expires_at__lte=settled_at,
            )
            if (
                contract_orders.filter(settled_at__isnull=False)
                .exclude(settlement_outcome=outcome)
                .exists()
            ):
                raise SnapshotError("conflicting_market_result")
            contract_orders.filter(settled_at__isnull=True).update(
                settlement_outcome=outcome,
                settled_at=settled_at,
            )

    @transaction.atomic
    def mark_risk(self, equity, daily_limit):
        row = self._locked(require_owner=True)
        day = row.db_now.astimezone(UTC).date()
        if row.risk_day != day:
            row.risk_day = day
            row.starting_equity = equity
            row.daily_halted = False
        elif (
            daily_limit is not None
            and row.last_risk_at
            and row.db_now - row.last_risk_at > RISK_GAP
        ):
            # A missed mark can hide a daily loss breach. Preserve the latch through restarts.
            row.daily_halted = True
        if daily_limit is not None and row.starting_equity - equity >= Decimal(str(daily_limit)):
            row.daily_halted = True
        row.last_risk_at = row.db_now
        row.save()
        return row.daily_halted

    @transaction.atomic
    def intent(self, generation, signal, artifact, buying_power, exposure, still_current):
        request = Assignment.objects.select_for_update().filter(pk=1).first()
        row = self._locked(require_owner=True)
        if (
            not request
            or not request.enabled
            or request.generation != generation
            or request.mode != "live"
            or not request.requested_version_id
            or (self.pinned_version and request.requested_version_id != self.pinned_version)
        ):
            raise SnapshotError("live_assignment_changed")
        if row.daily_halted:
            return None
        ticker, close, action, _ = signal
        expires_at = datetime.fromtimestamp(close, UTC)
        if (
            row.lease_until <= row.db_now + timedelta(seconds=2)
            or row.db_now >= expires_at
            or not still_current(signal)
        ):
            return None
        quantity = action["quantity"]
        limit = Decimal(str(action["limit_price"])) if action["order_type"] == "limit" else None
        price = reserve(quantity, limit)
        strategy = artifact["strategy"]
        risk = strategy.get("risk", {})
        orders = LiveOrder.objects.filter(ticker=ticker).exclude(status="ABORTED")
        if (
            price > buying_power
            or exposure + price > Decimal(str(risk.get("max_exposure", "Infinity")))
            or (
                "max_orders_per_contract" in risk
                and orders.count() >= risk["max_orders_per_contract"]
            )
            or (not strategy["pyramiding"] and orders.exclude(status__in=TERMINAL).exists())
        ):
            return None
        return LiveOrder.objects.create(
            client_id=uuid.uuid4().hex,
            version_id=request.requested_version_id,
            generation=generation,
            ticker=ticker,
            side=action["side"],
            quantity=quantity,
            limit_price=limit,
            expires_at=expires_at,
        )

    @transaction.atomic
    def abandon_unsent(self, order):
        self._locked(require_owner=True)
        LiveOrder.objects.filter(pk=order.pk, status="submitting").update(status="ABORTED")

    def orders_to_reconcile(self):
        return LiveOrder.objects.exclude(status__in=TERMINAL | {"ABORTED"}).order_by("submitted_at")

    def projection(self, open_rows, positions, balances, now):
        open_ids = set()
        for row in open_rows:
            if str(row.get("status", "")).upper() in TERMINAL:
                continue
            client_id = row.get("client_order_id")
            if (
                not client_id
                or not LiveOrder.objects.filter(pk=client_id, expires_at__gt=now).exists()
            ):
                raise SnapshotError("external_open_order")
            open_ids.add(client_id)

        intents = LiveOrder.objects.filter(expires_at__gt=now).exclude(status="ABORTED")
        if LiveOrder.objects.filter(expires_at__lte=now, status__in=WORKING).exists():
            raise SnapshotError("expired_contract_order_still_open")
        projected = list(positions)
        held = {}
        for position in positions:
            key = position["ticker"], position["side"]
            held[key] = held.get(key, Decimal(0)) + position["quantity"]

        reserved = Decimal(0)
        for order in intents:
            key = order.ticker, order.side
            held[key] = held.get(key, Decimal(0)) - order.filled_quantity
            pending = order.status in WORKING
            if pending != (order.client_id in open_ids):
                raise SnapshotError("open_orders_conflict_with_detail")
            remaining = (
                reserve(order.quantity - order.filled_quantity, order.limit_price)
                if pending
                else Decimal(0)
            )
            reserved += remaining
            projected.append(
                {
                    "ticker": order.ticker,
                    "status": "pending" if pending else "counted",
                    "reserved": str(remaining),
                    "side": order.side,
                }
            )
        if any(quantity < 0 for quantity in held.values()):
            raise SnapshotError("positions_conflict_with_cumulative_fills")
        buying_power = amount(balances["buying_power"])
        exposure = reserved + sum((Decimal(p["cost"]) for p in positions), Decimal(0))
        return projected, buying_power, exposure
