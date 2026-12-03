"""Poll and validate a requested strategy; this runner does not place orders."""

import argparse
import os
import sys
import time

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "frontend.settings")
import django

django.setup()

from django.db import connection, transaction
from django.utils import timezone

from backend.recorder.config import DEFAULT_STRATEGY_POLL_SECONDS, REPO_ROOT
from backend.recorder.paper_lock import runner_lock
from frontend.models import Assignment, RunnerStatus
from frontend.strategy_store import validate_version


def poll_once():
    """Acknowledge only the assignment locked and validated in this transaction."""
    with transaction.atomic():
        assignment = Assignment.objects.select_for_update().filter(pk=1).first()
        generation = assignment.generation if assignment else 0
        paper_requested = assignment and assignment.enabled and assignment.mode == "paper"
        version = assignment.requested_version if paper_requested else None
        state, reason, artifact = "paused", "No strategy requested.", None
        if paper_requested:
            try:
                if version is None:
                    raise ValueError("Missing strategy version.")
                artifact = validate_version(version)
                state, reason = "loaded", "Strategy loaded; trading is not implemented."
            except (TypeError, ValueError, KeyError):
                version = None
                state, reason = "error", "Strategy validation failed."
        RunnerStatus.objects.update_or_create(
            pk=1,
            defaults={
                "observed_generation": generation,
                "loaded_version": version,
                "state": state,
                "reason": reason,
                "last_successful_poll_at": timezone.now(),
            },
        )
    return artifact, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--interval",
        type=int,
        default=DEFAULT_STRATEGY_POLL_SECONDS,
        help="poll interval in seconds (default %(default)s)",
    )
    parser.add_argument("--once", action="store_true", help="poll once and exit")
    args = parser.parse_args()
    if args.interval < 1:
        parser.error("interval must be positive")
    if connection.vendor != "postgresql":
        print("A PostgreSQL DATABASE_URL is required.", file=sys.stderr)
        return 2
    lock_path = os.path.join(os.environ.get("RECORDER_DATA_DIR", str(REPO_ROOT / "backend/data/recorder")), ".paper-strategy.lock")
    try:
        with runner_lock(lock_path):
            return poll_loop(args)
    except OSError:
        print("Another runner is active or the runner lock is unavailable.", file=sys.stderr)
        return 1


def poll_loop(args):
    while True:
        try:
            artifact, state = poll_once()
            print(
                "Strategy loaded; trading is not implemented."
                if artifact
                else "Runner paused: strategy validation failed."
                if state == "error"
                else "Runner paused.",
                flush=True,
            )
        except Exception:  # noqa: BLE001 - database failures must pause the runner without logging credentials.
            artifact = None
            connection.close()
            print("Poll failed; runner paused.", file=sys.stderr, flush=True)
            if args.once:
                return 1
        if args.once:
            return 1 if state == "error" else 0
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
