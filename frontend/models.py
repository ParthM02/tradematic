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
