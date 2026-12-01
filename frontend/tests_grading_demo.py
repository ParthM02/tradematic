import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from django.test import TestCase, override_settings

from frontend.grading_demo import DEMO_DAY, prepare_replay_sample, seed_snapshot, snapshot_data
from frontend.models import (
    Assignment,
    BrokerObservation,
    LiveOrder,
    PaperAccount,
    SavedStrategyVersion,
)

SOURCE = """strategy "Grader example"
market prediction
assets BTC
contract_duration 15m
pyramiding false
when elapsed >= 2s:
    buy yes 1 contracts market
"""


@override_settings(TRADEMATIC_DEMO_MODE=True)
class GradingDemoTests(TestCase):
    def test_local_snapshot_pages_and_saving_use_only_demo_database(self):
        seed_snapshot()
        fixture = snapshot_data()
        expected = sum(
            record["model"] == "frontend.savedstrategyversion" for record in fixture["records"]
        )
        orders = PaperAccount.objects.get(pk=1).state["orders"]
        self.assertGreater(len(orders), 0)
        self.assertEqual(SavedStrategyVersion.objects.count(), expected)
        for model in (LiveOrder, Assignment, BrokerObservation):
            self.assertFalse(model.objects.exists())

        page = self.client.get("/")
        self.assertContains(page, "RECORDED DEMO")
        self.assertNotContains(page, "fonts.googleapis.com")
        self.assertNotContains(page, 'id="dashboard-live-toggle"')
        self.assertContains(self.client.get("/playground/"), "Save locally")
        self.assertNotContains(self.client.get("/saved-strategies/"), 'id="pause-strategy"')
        self.assertNotContains(self.client.get("/market-viewer/"), "Fetch Kaggle snapshot")

        status = self.client.get("/api/runner/status/?dashboard=1").json()
        self.assertEqual(status["demo"]["captured_at"], fixture["captured_at"])
        self.assertGreater(status["paper"]["fills"], 0)
        self.assertIsNone(status["live"])
        self.assertTrue(self.client.get("/api/paper/orders/").json()["orders"])
        result = self.client.post(
            "/api/strategy/versions/",
            json.dumps({"source": SOURCE}),
            content_type="application/json",
        )
        self.assertEqual(result.status_code, 201)
        version = result.json()["id"]
        seed_snapshot()
        self.assertEqual(SavedStrategyVersion.objects.count(), expected + 1)
        self.assertEqual(self.client.get(f"/api/strategy/versions/{version}/").status_code, 200)

        with patch(
            "frontend.views.kaggle_snapshot.start", side_effect=AssertionError("network job")
        ):
            self.assertEqual(self.client.post("/api/markets/snapshot/").status_code, 409)
        self.assertEqual(self.client.post("/api/broker/reconciliation/refresh/").status_code, 409)
        self.assertEqual(self.client.post("/api/strategy/assignment/").status_code, 409)

    def test_demo_prices_drive_viewer_and_script_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "capture"
            prepare_replay_sample(sample)
            with (
                patch("frontend.engine.DEMO_CAPTURE", sample),
                patch("frontend.market_viewer.DEMO_CAPTURE", sample),
                patch(
                    "frontend.engine.current_snapshot", side_effect=AssertionError("Kaggle path")
                ),
            ):
                for duration in ("15m", "hourly"):
                    filters = {"asset": "BTC", "duration": duration, "date": DEMO_DAY}
                    markets = self.client.get("/api/markets/", filters).json()["markets"]
                    self.assertTrue(markets)
                    series = self.client.get(
                        "/api/market-series/", {**filters, "ticker": markets[0]["ticker"]}
                    ).json()
                    self.assertTrue(series["quotes"] and series["spot"])
                    self.assertIsNotNone(series["market"]["strike"])
                    response = self.client.post(
                        "/api/strategy/replay/",
                        json.dumps(
                            {
                                "source": SOURCE.replace("15m", duration),
                                "start": DEMO_DAY,
                                "end": DEMO_DAY,
                            }
                        ),
                        content_type="application/json",
                    )
                    self.assertEqual(response.status_code, 200, response.content)
                    report = response.json()
                    self.assertGreater(report["trades"], 0)
                    self.assertIsNone(report["sharpe"])
                    self.assertEqual(report["sharpe_reason"], "Needs at least 2 daily returns")
