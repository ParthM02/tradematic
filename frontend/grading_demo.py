"""Prepare a credential-free grading workspace on the local machine."""

import gzip
import json
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

from django.conf import settings

from backend.recorder.config import REPO_ROOT

FIXTURE = Path(__file__).with_name("fixtures") / "grading_snapshot.json"
DEMO_DAY = "2026-11-18"
DEMO_CAPTURE = REPO_ROOT / "backend/data/recorded_demo_v1"
PAPER_MODELS = {"frontend.savedstrategy", "frontend.savedstrategyversion", "frontend.paperaccount"}


def demo_context(request):
    return {"grading_demo": settings.TRADEMATIC_DEMO_MODE, "demo_replay_date": DEMO_DAY}


def snapshot_data():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def seed_snapshot():
    from django.core import serializers
    from django.db import connection, transaction

    from frontend.models import PaperAccount

    if not settings.TRADEMATIC_DEMO_MODE or connection.vendor != "sqlite":
        raise RuntimeError("The grading snapshot requires the local demo database.")
    with transaction.atomic():
        # The account remains present after a reset, preserving changes across restarts.
        if PaperAccount.objects.filter(pk=1).exists():
            return
        records = snapshot_data()["records"]
        if {record["model"] for record in records} != PAPER_MODELS:
            raise ValueError("Unexpected tables in the grading snapshot.")
        for entry in serializers.deserialize("json", json.dumps(records)):
            entry.save()


def _demo_ticks():
    start = datetime.fromisoformat(DEMO_DAY).replace(tzinfo=UTC)
    for offset in range(2):
        hour = start + timedelta(hours=offset)
        stamp = hour.strftime("%Y%m%dT%H")
        hour_ns = int(hour.timestamp()) * 10**9
        streams = {stream: [] for stream in ("webull", "coinbase", "markets", "settlements")}

        def emit(stream, kind, second, data, *, streams=streams, hour_ns=hour_ns):
            streams[stream].append(
                {
                    "recv_ns": hour_ns + second * 10**9,
                    "src": "kalshi" if stream in {"markets", "settlements"} else stream,
                    "type": kind,
                    "data": data,
                }
            )

        for asset, base, step in (("BTC", 91_000, 50), ("ETH", 3_150, 5), ("SOL", 142, 0.5)):
            markets = []
            for duration, prefix in ((900, f"KX{asset}15M"), (3600, f"KX{asset}D")):
                for opens in range(0, 3600, duration):
                    for rung in range(-2, 3) if duration == 3600 else (0,):
                        symbol = f"{prefix}-DEMO-{stamp}-{opens:04}-{rung + 2}"
                        strike = base + rung * step
                        closes = opens + duration
                        emit(
                            "markets",
                            "market",
                            opens,
                            {
                                "ticker": symbol,
                                "floor_strike": strike,
                                "open_time": (hour + timedelta(seconds=opens)).isoformat(),
                                "close_time": (hour + timedelta(seconds=closes)).isoformat(),
                            },
                        )
                        direction = 1 if (opens // 900 + offset) % 3 else -1
                        result = (
                            "yes"
                            if direction > 0 and rung <= 1 or direction < 0 and rung == -2
                            else "no"
                        )
                        emit(
                            "settlements",
                            "settlement",
                            closes,
                            {"ticker": symbol, "result": result},
                        )
                        markets.append((symbol, opens, closes, rung, direction))

            for second in range(0, 3600, 5):
                trend = ((second % 900) / 900) * (1 if (second // 900 + offset) % 3 else -1)
                spot = base + step * trend
                emit(
                    "coinbase",
                    "ticker",
                    second,
                    {
                        "product_id": f"{asset}-USD",
                        "time": (hour + timedelta(seconds=second)).isoformat(),
                        "best_bid": spot - step / 100,
                        "best_ask": spot + step / 100,
                    },
                )
                for symbol, opens, closes, rung, direction in markets:
                    if opens <= second < closes:
                        move = (second - opens) / (closes - opens) * direction
                        yes = round(0.60 + move * 0.16 - rung * 0.085, 4)
                        emit(
                            "webull",
                            "event-quote",
                            second,
                            {
                                "basic": {"symbol": symbol},
                                "yes_bids": [{"price": yes, "size": 15}],
                                "no_bids": [{"price": round(0.98 - yes, 4), "size": 15}],
                            },
                        )
        yield stamp, streams


def prepare_replay_sample(destination):
    from frontend.kaggle_snapshot import _prepare_replay

    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        capture = Path(staging) / "capture"
        for stamp, streams in _demo_ticks():
            for stream, records in streams.items():
                day = capture / stream / stamp[:8]
                day.mkdir(parents=True, exist_ok=True)
                with gzip.open(day / f"{stream}_{stamp}.jsonl.gz", "wt", encoding="utf-8") as file:
                    for record in sorted(records, key=lambda row: row["recv_ns"]):
                        file.write(json.dumps(record) + "\n")
        _prepare_replay(capture)
        capture.rename(destination)


def prepare_demo():
    from django.core.management import call_command

    from backend.recorder.paper_lock import runner_lock

    with runner_lock(DEMO_CAPTURE.parent / ".grading-demo.lock"):
        call_command("migrate", interactive=False, skip_checks=True, verbosity=0)
        seed_snapshot()
        prepare_replay_sample(DEMO_CAPTURE)
