import uuid
from typing import ClassVar

from django.db import models


class SavedStrategy(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    owner = models.CharField(max_length=255)
    name = models.CharField(max_length=80)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "tradematic_strategies"
        constraints: ClassVar = [
            models.UniqueConstraint(fields=["owner", "name"], name="tradematic_strategy_owner_name")
        ]


class SavedStrategyVersion(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    strategy = models.ForeignKey(SavedStrategy, on_delete=models.PROTECT, related_name="versions")
    version_number = models.PositiveIntegerField()
    artifact = models.JSONField()
    artifact_sha256 = models.CharField(max_length=64)
    schema_version = models.PositiveIntegerField()
    language_version = models.PositiveIntegerField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "tradematic_strategy_versions"
        constraints: ClassVar = [
            models.UniqueConstraint(
                fields=["strategy", "version_number"], name="tradematic_strategy_version_number"
            )
        ]


class Assignment(models.Model):
    id = models.PositiveSmallIntegerField(primary_key=True, default=1, editable=False)
    generation = models.PositiveBigIntegerField(default=0)
    enabled = models.BooleanField(default=False)
    mode = models.CharField(max_length=5, choices=[("paper", "Paper"), ("live", "Live")], default="paper")
    requested_version = models.ForeignKey(
        SavedStrategyVersion, null=True, blank=True, on_delete=models.PROTECT
    )
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "tradematic_assignment"
        constraints: ClassVar = [
            models.CheckConstraint(condition=models.Q(id=1), name="tradematic_single_assignment")
        ]


class RunnerStatus(models.Model):
    id = models.PositiveSmallIntegerField(primary_key=True, default=1, editable=False)
    observed_generation = models.PositiveBigIntegerField(null=True)
    loaded_version = models.ForeignKey(
        SavedStrategyVersion, null=True, blank=True, on_delete=models.PROTECT
    )
    state = models.CharField(max_length=20, default="stopped")
    reason = models.CharField(max_length=255, blank=True)
    last_successful_poll_at = models.DateTimeField(null=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "tradematic_runner_status"
        constraints: ClassVar = [
            models.CheckConstraint(condition=models.Q(id=1), name="tradematic_single_runner")
        ]


class PaperAccount(models.Model):
    id = models.PositiveSmallIntegerField(primary_key=True, default=1, editable=False)
    state = models.JSONField(default=dict)
    revision = models.PositiveBigIntegerField(default=0)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "tradematic_paper_account"
        constraints: ClassVar = [models.CheckConstraint(condition=models.Q(id=1), name="tradematic_single_paper_account")]


class PaperEvent(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    strategy_version = models.ForeignKey(SavedStrategyVersion, null=True, on_delete=models.PROTECT)
    kind = models.CharField(max_length=24)
    event_at = models.DateTimeField()
    data = models.JSONField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "tradematic_paper_events"


class BrokerObservation(models.Model):
    """Latest read-only Webull observation per environment."""

    environment = models.CharField(max_length=12, primary_key=True)
    refresh_requested_at = models.DateTimeField(null=True)
    started_at = models.DateTimeField(null=True)
    observed_at = models.DateTimeField(null=True)
    status = models.CharField(max_length=20, default="failed")
    snapshot = models.JSONField(default=dict)
    issues = models.JSONField(default=dict)

    class Meta:
        db_table = "tradematic_broker_observations"


class LiveRunner(models.Model):
    """Lease and last reported state for the single live account."""

    id = models.PositiveSmallIntegerField(primary_key=True, default=1, editable=False)
    account_hash = models.CharField(max_length=64, blank=True)
    owner = models.UUIDField(null=True)
    lease_until = models.DateTimeField(null=True)
    generation = models.PositiveBigIntegerField(null=True)
    version = models.ForeignKey(SavedStrategyVersion, null=True, on_delete=models.PROTECT)
    status = models.CharField(max_length=20, default="paused")
    reason = models.CharField(max_length=120, blank=True)
    updated_at = models.DateTimeField(auto_now=True)
    last_poll_at = models.DateTimeField(null=True)
    risk_day = models.DateField(null=True)
    starting_equity = models.DecimalField(max_digits=24, decimal_places=8, null=True)
    daily_halted = models.BooleanField(default=False)
    last_risk_at = models.DateTimeField(null=True)

    class Meta:
        db_table = "tradematic_live_runner"
        constraints: ClassVar = [
            models.CheckConstraint(condition=models.Q(id=1), name="tradematic_single_live_runner")
        ]


class LiveOrder(models.Model):
    client_id = models.CharField(max_length=32, primary_key=True)
    version = models.ForeignKey(SavedStrategyVersion, on_delete=models.PROTECT)
    generation = models.PositiveBigIntegerField()
    ticker = models.CharField(max_length=96, db_index=True)
    side = models.CharField(max_length=3)
    quantity = models.PositiveIntegerField()
    limit_price = models.DecimalField(max_digits=8, decimal_places=6, null=True)
    expires_at = models.DateTimeField(db_index=True)
    submitted_at = models.DateTimeField(auto_now_add=True)
    status = models.CharField(max_length=32, default="submitting", db_index=True)
    broker_order_id = models.CharField(max_length=96, blank=True)
    filled_quantity = models.DecimalField(max_digits=24, decimal_places=8, default=0)
    filled_price = models.DecimalField(max_digits=12, decimal_places=8, null=True)
    settlement_outcome = models.CharField(max_length=3, blank=True, default="", db_default="")
    settled_at = models.DateTimeField(null=True)
    broker_fees = models.DecimalField(max_digits=24, decimal_places=8, null=True)
    fees_checked_at = models.DateTimeField(null=True)

    @property
    def gross_payout(self):
        if not self.settlement_outcome or not self.filled_quantity:
            return None
        return self.filled_quantity if self.side == self.settlement_outcome else 0

    class Meta:
        db_table = "tradematic_live_orders"


class LiveSettlement(models.Model):
    activity_id = models.CharField(max_length=96, primary_key=True)
    ticker = models.CharField(max_length=96, db_index=True)
    amount = models.DecimalField(max_digits=24, decimal_places=8)
    occurred_at = models.DateTimeField()

    class Meta:
        db_table = "tradematic_live_settlements"
