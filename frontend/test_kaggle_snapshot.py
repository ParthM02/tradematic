import gzip
import io
import json
import os
import tarfile
import zipfile
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from frontend import kaggle_snapshot, market_viewer, script_replay
from frontend.strategy_language import compile_strategy

DAY = "2026-12-01"
DAY_ID = "20261201"
BASE = datetime.fromisoformat(DAY).replace(tzinfo=UTC)
DATASET = "owner/replay-captures"


def capture_zip(path, *, bid="100"):
    def capture(src, kind, payloads):
        records = [
            {
                "recv_ns": int(BASE.timestamp() * 10**9) + i * 10**9,
                "src": src,
                "type": kind,
                "data": data,
            }
            for i, data in enumerate(payloads)
        ]
        return gzip.compress(("\n".join(map(json.dumps, records)) + "\n").encode(), mtime=0)

    tickers = ["KXBTC15M-TEST", "KXBTCD-TEST"]
    archive = io.BytesIO()
    quotes = []
    for ticker in tickers * 4:
        quotes.append(
            {
                "basic": {"symbol": ticker},
                "yes_bids": [{"price": "0.55", "size": "3"}],
                "no_bids": [{"price": "0.4", "size": "3"}],
            }
        )
    fields = {
        "webull": capture("webull", "event-quote", quotes),
        "coinbase": capture(
            "coinbase",
            "ticker",
            [
                {
                    "product_id": "BTC-USD",
                    "time": BASE.isoformat(),
                    "best_bid": bid,
                    "best_ask": "102",
                }
            ]
            * 8,
        ),
        "markets": capture(
            "kalshi",
            "market",
            [
                {
                    "ticker": ticker,
                    "open_time": BASE.isoformat(),
                    "close_time": DAY + close,
                    "floor_strike": "100",
                }
                for ticker, close in zip(
                    tickers, ("T00:15:00+00:00", "T01:00:00+00:00"), strict=True
                )
            ],
        ),
        "settlements": capture(
            "kalshi", "settlement", [{"ticker": ticker, "result": "yes"} for ticker in tickers]
        ),
    }
    with zipfile.ZipFile(path, "w") as snapshot, tarfile.open(fileobj=archive, mode="w") as daily:
        for stream, payload in fields.items():
            name = f"{stream}_{DAY_ID}T00.jsonl.gz"
            if stream in {"markets", "settlements"}:
                member = tarfile.TarInfo(f"{DAY_ID}/{name}")
                member.size = len(payload)
                daily.addfile(member, io.BytesIO(payload))
            else:
                snapshot.writestr(f"{DAY_ID}/{name}", payload)
        daily.close()
        snapshot.writestr(f"{DAY_ID}.tar", archive.getvalue())
        snapshot.writestr("README.txt", "Kaggle recorder dataset")


def test_snapshot_is_published_and_used_by_both_viewer_and_replay(monkeypatch, tmp_path):
    monkeypatch.setattr(kaggle_snapshot, "CACHE", tmp_path)
    versions = iter([13, 13, 14, 15])
    monkeypatch.setattr(kaggle_snapshot, "_latest_version", lambda *_: (next(versions), 0))
    downloaded = []
    stages = []

    def download(version, *, path, quiet, unzip):
        downloaded.append(version)
        if version.endswith("/15"):
            raise OSError("Interrupted transfer")
        capture_zip(path / "replay-captures.zip", bid="101" if version.endswith("/14") else "100")

    api = SimpleNamespace(dataset_download_files=download)
    result = kaggle_snapshot.import_snapshot(api, DATASET, tmp_path, stages.append)
    assert result["latest_date"] == DAY
    assert stages == [
        "Downloading Kaggle version 13…",
        "Preparing replay data from Kaggle version 13…",
    ]
    assert (
        "already ready"
        in kaggle_snapshot.import_snapshot(api, DATASET, tmp_path, stages.append)["message"]
    )
    assert downloaded == [f"{DATASET}/13"]
    previous = kaggle_snapshot.current_snapshot()

    for duration, ticker in (("15m", "KXBTC15M-TEST"), ("hourly", "KXBTCD-TEST")):
        market = market_viewer.series("BTC", duration, DAY, ticker)
        assert market["market"]["strike"] == 100
        assert market["quotes"][0]["bid"] == 0.55
        assert market["spot"][0]["price"] == 101
        artifact = compile_strategy(
            f'strategy "Imported snapshot"\nmarket prediction\nassets BTC\ncontract_duration {duration}\n'
            "pyramiding false\nmax_orders_per_contract 1\nwhen elapsed >= 2s:\n"
            "    buy yes 1 contracts market\n"
        )
        output = script_replay.run(artifact, BASE, BASE.replace(hour=2))
        assert output["points"]

    kaggle_snapshot.import_snapshot(api, DATASET, tmp_path, stages.append)
    current = kaggle_snapshot.current_snapshot()
    assert current.name == "14"
    unchanged_part = f"parquet/wb_quote.parquet/webull_{DAY_ID}T00.parquet"
    assert os.path.samefile(previous / unchanged_part, current / unchanged_part)
    assert market_viewer.series("BTC", "15m", DAY, "KXBTC15M-TEST")["spot"][0]["price"] == 101.5
    with pytest.raises(OSError, match="Interrupted transfer"):
        kaggle_snapshot.import_snapshot(api, DATASET, tmp_path, stages.append)
    assert kaggle_snapshot.current_snapshot() == current


def test_snapshot_job_is_local_csrf_protected_and_single_instance(monkeypatch, tmp_path):
    import django
    from django.test import Client

    django.setup()
    monkeypatch.setattr(kaggle_snapshot, "CACHE", tmp_path)
    client = Client(enforce_csrf_checks=True, HTTP_HOST="localhost")
    url = "/api/markets/snapshot/"
    assert client.get(url).json()["state"] == "idle"
    assert client.post(url).status_code == 403
    page = client.get("/market-viewer/")
    assert b"Fetch Kaggle snapshot" in page.content
    csrf = page.cookies["csrftoken"].value
    assert client.post(url, HTTP_X_CSRFTOKEN=csrf, REMOTE_ADDR="10.0.0.1").status_code == 403

    with kaggle_snapshot._locked_file(tmp_path):
        response = client.post(url, HTTP_X_CSRFTOKEN=csrf)
        assert response.status_code == 202
        assert response.json()["state"] == "running"

    kaggle_snapshot.write_json("status.json", {"state": "running"}, tmp_path)
    assert client.get(url).json()["state"] == "failed"
