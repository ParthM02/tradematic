import json
import queue
from contextlib import nullcontext
from datetime import timedelta
from io import StringIO
from unittest.mock import patch

from django.db import DatabaseError, OperationalError
from django.test import Client, TestCase, override_settings
from django.utils import timezone

from backend.strategy_runner import main, poll_once
from backend.recorder.paper_store import AssignmentChanged, LedgerChanged, PaperStore
from backend.recorder.paper_worker import poll_unchanged
from backend.recorder.reconcile_webull import save_observation
from frontend.models import Assignment, BrokerObservation, PaperAccount, PaperEvent, RunnerStatus, SavedStrategyVersion
from frontend.strategy_language import compile_strategy
from frontend.strategy_runtime import validate_artifact

SOURCE = """strategy "Test strategy"
market prediction
assets BTC
contract_duration 15m
pyramiding false
when elapsed >= 1m:
    buy yes 1 contracts limit 60c
"""


class BrokerObservationTests(TestCase):
    def test_latest_attempt_is_stored_without_displaying_the_account_snapshot(self):
        now = timezone.now()
        snapshot = {
            "positions": [{"symbol": "KXBTC15M-TEST", "quantity": "2"}],
            "open_orders": [],
        }
        self.assertEqual(save_observation("prod", now, "needs_review", snapshot, {}), 1)
        self.assertEqual(
            save_observation("prod", now - timedelta(seconds=1), "failed", {}, {}), 0
        )
        response = self.client.get("/broker-reconciliation/")
        self.assertNotContains(response, "KXBTC15M-TEST")
        self.assertNotContains(response, "Needs review")
        self.assertIn("no-store", response.headers["Cache-Control"])
        self.assertEqual(
            self.client.get("/broker-reconciliation/", REMOTE_ADDR="10.0.0.1").status_code, 403
        )
        self.assertEqual(BrokerObservation.objects.count(), 1)
        self.assertEqual(BrokerObservation.objects.get(environment="prod").snapshot, snapshot)


@override_settings(STRATEGY_ALLOW_SQLITE=True)
class StrategyWorkflowTests(TestCase):
    def save(self, source=SOURCE):
        response = self.client.post(
            "/api/strategy/versions/",
            data=json.dumps({"source": source}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 201)
        return response.json()

    def assign(self, enabled, version_id=None):
        return self.client.post(
            "/api/strategy/assignment/",
            data=json.dumps({"enabled": enabled, "version_id": version_id}),
            content_type="application/json",
        )

    def test_easy_builder_save_and_saved_page_workflow(self):
        page = self.client.get("/saved-strategies/")
        self.assertEqual(page.status_code, 200)
        self.assertContains(page, "Saved strategies")
        generated = self.client.get(
            "/api/strategy/builder/",
            {"asset": "BTC", "strategy_name": 'A "named" strategy'},
        )
        self.assertEqual(generated.status_code, 200)
        saved = self.save(generated.json()["source"])
        self.assertEqual(saved["name"], 'A "named" strategy')
        self.assertEqual(self.assign(True, saved["id"]).status_code, 200)
        poll_once()
        status = self.client.get("/api/runner/status/").json()
        self.assertEqual(status["requested"]["version_id"], saved["id"])
        self.assertEqual(status["reported"]["version_id"], saved["id"])
        self.assertEqual(self.assign(False).status_code, 200)

    def test_previous_compiler_artifacts_remain_valid(self):
        legacy = compile_strategy(SOURCE, legacy_name=True)
        self.assertEqual(legacy["strategy"]["name"], "max_daily_loss")
        self.assertEqual(validate_artifact(legacy), legacy)
        self.assertEqual(compile_strategy(SOURCE)["strategy"]["name"], "Test strategy")

    def test_background_poll_checks_generation_without_changing_runner_state(self):
        first = self.save()
        self.assign(True, first["id"])
        poll_once()
        results = queue.Queue()
        with patch("django.db.connection.close"):
            poll_unchanged(1, first["id"], results)
            self.assertEqual(results.get_nowait(), "unchanged")
            self.assertEqual(RunnerStatus.objects.get().state, "loaded")
            self.assign(False)
            poll_unchanged(1, first["id"], results)
            self.assertEqual(results.get_nowait(), "changed")
            self.assertEqual(RunnerStatus.objects.get().observed_generation, 1)

    def test_background_poll_reports_database_failure(self):
        results = queue.Queue()
        with patch("django.db.connection.close"), patch(
            "frontend.models.Assignment.objects.filter", side_effect=DatabaseError("offline")
        ):
            poll_unchanged(1, None, results)
        self.assertEqual(results.get_nowait(), "error")

    def test_paper_history_shows_order_results_and_pages(self):
        version = self.save()
        orders = [
            {"id": str(i), "ticker": f"KXBTC15M-{i}", "side": "yes", "quantity": 1,
             "status": "settled" if i == 26 else "pending", "type": "limit", "limit": 0.6,
             "submitted_at": 1000 + i, "version_id": version["id"],
             **({"outcome": "yes", "cost": "0.61", "fill_price": 0.6, "filled_at": 1001 + i} if i == 26 else {})}
            for i in range(27)
        ]
        orders[0].update(status="filled", quantity=3, fill_price=0.5)
        PaperAccount.objects.create(
            state={"schema": 1, "orders": orders, "cash": "100", "daily_halted": False}
        )
        response = self.client.get("/api/paper/orders/")
        self.assertEqual(response.status_code, 200)
        page = response.json()
        self.assertEqual(len(page["orders"]), 25)
        self.assertEqual(page["next_offset"], 25)
        self.assertEqual(page["orders"][0]["ticker"], "KXBTC15M-26")
        self.assertEqual(page["orders"][0]["realized_pnl"], "0.39")
        self.assertEqual(page["orders"][0]["strategy"], "Test strategy · v1")
        self.assertIsNone(page["orders"][1]["realized_pnl"])
        self.assertEqual(len(self.client.get("/api/paper/orders/?offset=25").json()["orders"]), 2)
        summary = self.client.get("/api/runner/status/").json()["paper"]
        self.assertEqual(summary["open_contracts"], 3)
        self.assertEqual(summary["fills"], 2)
        self.assertEqual(len(PaperAccount.objects.get().state["orders"]), 27)
        self.assertEqual(self.client.get("/api/paper/orders/?offset=-1").status_code, 400)
        self.assertEqual(self.client.get("/api/paper/orders/", REMOTE_ADDR="10.0.0.1").status_code, 403)

    def test_clear_paper_history_resets_active_account_and_fences_stale_writes(self):
        version = self.save()
        self.assign(True, version["id"])
        account = PaperAccount.objects.create(
            state={
                "schema": 1, "orders": [{"status": "filled"}, {"status": "pending"}],
                "capital": "100", "cash": "87", "day": 1, "daily_start": "89", "daily_halted": True,
            },
            revision=8,
        )
        for kind in ("order", "fill", "settlement", "daily_loss"):
            PaperEvent.objects.create(kind=kind, event_at=timezone.now(), data={})
        endpoint = "/api/paper/orders/clear/"
        self.assertEqual(self.client.get(endpoint).status_code, 405)
        self.assertEqual(self.client.post(endpoint, REMOTE_ADDR="10.0.0.1").status_code, 403)
        self.assertEqual(Client(enforce_csrf_checks=True).post(endpoint).status_code, 403)
        self.assertEqual(self.client.post(endpoint).json(), {"cleared_orders": 2})
        account.refresh_from_db()
        self.assertEqual(account.revision, 9)
        self.assertEqual(account.state["orders"], [])
        self.assertEqual(account.state["cash"], "100")
        self.assertFalse(account.state["daily_halted"])
        self.assertIsNone(account.state["daily_start"])
        self.assertFalse(PaperEvent.objects.exists())
        assignment = Assignment.objects.get()
        self.assertTrue(assignment.enabled)
        self.assertEqual(assignment.generation, 1)
        self.assertEqual(str(assignment.requested_version_id), version["id"])
        stale_store = PaperStore("100")
        stale_store.revision = 8
        with self.assertRaises(LedgerChanged):
            stale_store.commit(account.state, "risk_day", timezone.now().timestamp(), {}, None, 0)

    def test_paper_history_empty_and_malformed_state(self):
        self.assertEqual(self.client.get("/api/paper/orders/").json()["orders"], [])
        PaperAccount.objects.create(state={"schema": 1, "orders": [{"status": "settled"}]})
        self.assertEqual(self.client.get("/api/paper/orders/").status_code, 503)

    def test_paper_portfolio_aggregates_positions_reserves_and_strategy_results(self):
        first, second = self.save(), self.save()
        PaperAccount.objects.create(state={
            "cash": "97.21", "daily_halted": False,
            "orders": [
                {"status": "pending", "reserved": "0.61"},
                {"status": "expired", "reserved": "0.81"},
                {"ticker": "BTC", "side": "yes", "status": "filled", "quantity": 2,
                 "cost": "1.02", "version_id": first["id"]},
                {"ticker": "BTC", "side": "yes", "status": "filled", "quantity": 1,
                 "cost": "0.63", "version_id": second["id"]},
                {"ticker": "BTC", "side": "no", "status": "filled", "quantity": 1,
                 "cost": "0.40", "version_id": first["id"]},
                {"status": "settled", "side": "no", "outcome": "yes", "quantity": 1,
                 "cost": "0.70", "version_id": first["id"]},
            ],
        })
        paper = self.client.get("/api/runner/status/").json()["paper"]
        portfolio = paper["portfolio"]
        self.assertEqual(portfolio["available_cash"], "96.60")
        self.assertEqual(portfolio["reserved_cash"], "0.61")
        self.assertEqual(
            [(row["side"], row["quantity"], row["cost_basis"], row["average_cost"])
             for row in portfolio["positions"]],
            [("no", 1, "0.40", "0.40"), ("yes", 3, "1.65", "0.55")],
        )
        self.assertEqual(portfolio["strategies"], [
            {"strategy": "Test strategy · v1", "fills": 3, "settled": 1, "realized_pnl": "-0.70"},
            {"strategy": "Test strategy · v2", "fills": 1, "settled": 0, "realized_pnl": "0"},
        ])
        self.assertEqual(paper["realized_pnl"], "-0.70")

    def test_save_load_activate_acknowledge_and_pause(self):
        first, second = self.save(), self.save()
        self.assertEqual((first["version"], second["version"]), (1, 2))
        self.assertFalse(Assignment.objects.exists())
        loaded = self.client.get(f"/api/strategy/versions/{first['id']}/").json()
        self.assertEqual(loaded["artifact"]["source"], SOURCE)
        self.assertEqual(self.assign(True, second["id"]).json()["generation"], 1)
        artifact, state = poll_once()
        self.assertEqual(artifact["source"], SOURCE)
        self.assertEqual(state, "loaded")
        state = self.client.get("/api/runner/status/").json()
        self.assertEqual(state["reported"]["state"], "loaded")
        self.assertEqual(state["reported"]["generation"], state["requested"]["generation"])
        self.assertEqual(self.assign(False).json()["generation"], 2)
        self.assertEqual(poll_once(), (None, "paused"))
        self.assertEqual(RunnerStatus.objects.get().state, "paused")

    def test_tampered_artifact_and_failed_ack_fail_closed(self):
        version = self.save()
        self.assertEqual(self.assign(True, version["id"]).status_code, 200)
        SavedStrategyVersion.objects.filter(pk=version["id"]).update(artifact_sha256="0" * 64)
        self.assertEqual(poll_once(), (None, "error"))
        self.assertEqual(RunnerStatus.objects.get().state, "error")
        self.assertIsNone(RunnerStatus.objects.get().loaded_version)
        with (
            patch(
                "backend.strategy_runner.RunnerStatus.objects.update_or_create",
                side_effect=RuntimeError("offline"),
            ),
            self.assertRaises(RuntimeError),
        ):
            poll_once()
        self.assertEqual(RunnerStatus.objects.get().state, "error")

    def test_remote_requests_are_denied_and_stale_status_is_unknown(self):
        self.assertEqual(
            self.client.get("/api/strategy/versions/", REMOTE_ADDR="192.0.2.5").status_code, 403
        )
        self.assertEqual(
            self.client.post(
                "/api/strategy/assignment/",
                data='{"enabled":false}',
                content_type="application/json",
                REMOTE_ADDR="192.0.2.5",
            ).status_code,
            403,
        )
        RunnerStatus.objects.create(
            state="loaded", last_successful_poll_at=timezone.now() - timedelta(minutes=36)
        )
        self.assertEqual(
            self.client.get("/api/runner/status/").json()["reported"]["state"], "unknown"
        )

    def test_invalid_assignments_are_rejected(self):
        self.assertEqual(self.assign(True, "not-a-uuid").status_code, 400)
        self.assertEqual(self.assign(True, None).status_code, 400)

    @override_settings(STRATEGY_ALLOW_SQLITE=False)
    def test_missing_postgres_never_silently_saves_locally(self):
        response = self.client.post(
            "/api/strategy/versions/",
            data=json.dumps({"source": SOURCE}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 503)
        self.assertIn("Postgres is not configured", response.json()["error"])
        self.assertFalse(SavedStrategyVersion.objects.exists())

    def test_future_poll_timestamp_is_not_reported_as_fresh(self):
        RunnerStatus.objects.create(
            state="loaded", last_successful_poll_at=timezone.now() + timedelta(minutes=5)
        )
        self.assertEqual(
            self.client.get("/api/runner/status/").json()["reported"]["state"], "unknown"
        )

    def test_database_failure_returns_safe_error(self):
        with patch(
            "frontend.views.SavedStrategyVersion.objects.filter",
            side_effect=DatabaseError("secret connection details"),
        ):
            response = self.client.get("/api/strategy/versions/")
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("secret connection details", response.content.decode())

    def test_state_changes_require_csrf(self):
        client = Client(enforce_csrf_checks=True)
        client.get("/playground/")
        payload = json.dumps({"source": SOURCE})
        response = client.post(
            "/api/strategy/versions/", data=payload, content_type="application/json"
        )
        self.assertEqual(response.status_code, 403)
        token = client.cookies["csrftoken"].value
        response = client.post(
            "/api/strategy/versions/",
            data=payload,
            content_type="application/json",
            HTTP_X_CSRFTOKEN=token,
        )
        self.assertEqual(response.status_code, 201)

    def test_single_poll_returns_failure_for_invalid_strategy(self):
        with (
            patch("backend.strategy_runner.connection") as mock_connection,
            patch("backend.strategy_runner.runner_lock", return_value=nullcontext()),
            patch("backend.strategy_runner.poll_once", return_value=(None, "error")),
            patch("sys.argv", ["strategy_runner", "--once"]),
            patch("sys.stdout", new_callable=StringIO) as output,
        ):
            mock_connection.vendor = "postgresql"
            self.assertEqual(main(), 1)
            self.assertIn("validation failed", output.getvalue())

    def test_saved_versions_can_be_paged_past_first_hundred(self):
        saved = self.save()
        first = SavedStrategyVersion.objects.get(pk=saved["id"])
        SavedStrategyVersion.objects.bulk_create(
            [
                SavedStrategyVersion(
                    strategy=first.strategy,
                    version_number=i,
                    artifact=first.artifact,
                    artifact_sha256=first.artifact_sha256,
                    schema_version=first.schema_version,
                    language_version=first.language_version,
                )
                for i in range(2, 102)
            ]
        )
        page1 = self.client.get("/api/strategy/versions/").json()
        page2 = self.client.get("/api/strategy/versions/", {"offset": page1["next_offset"]}).json()
        self.assertEqual(len(page1["versions"]), 100)
        self.assertEqual(len(page2["versions"]), 1)
        self.assertIsNone(page2["next_offset"])
        self.assertEqual(len({row["id"] for row in page1["versions"] + page2["versions"]}), 101)
        self.assertEqual(
            self.client.get("/api/strategy/versions/", {"offset": "-1"}).status_code, 400
        )

    def test_paper_ledger_preserves_state_and_blocks_stale_assignment(self):
        version = self.save()
        self.assertEqual(self.assign(True, version["id"]).status_code, 200)
        store = PaperStore("100")
        state = store.load()
        state["cash"] = "99"
        store.commit(state, "order", timezone.now().timestamp(), {"id":"paper"}, version["id"], 1)
        self.assertEqual(PaperStore("999").load()["cash"], "99")
        self.assign(False)
        with self.assertRaises(AssignmentChanged):
            store.commit(state, "order", timezone.now().timestamp(), {"id":"other"}, version["id"], 1)

    def test_paper_ledger_rejects_stale_writer(self):
        first, second = PaperStore("100"), PaperStore("100")
        first_state, second_state = first.load(), second.load()
        first.commit(first_state, "risk_day", timezone.now().timestamp(), {}, None, 0)
        with self.assertRaises(LedgerChanged):
            second.commit(second_state, "risk_day", timezone.now().timestamp(), {}, None, 0)

    def test_paper_ledger_retries_once_at_original_revision(self):
        store = PaperStore("100")
        store.revision = 12
        with (
            patch("backend.recorder.paper_store.connection") as db,
            patch("backend.recorder.paper_store.time.time", return_value=1001),
            patch.object(
                store, "_commit_postgres", side_effect=[OperationalError(), LedgerChanged()]
            ) as write,
        ):
            db.vendor = "postgresql"
            db.in_atomic_block = False
            with self.assertRaises(LedgerChanged):
                store.commit({}, "order", 1000, {"close": 1100}, None, 1)
            db.close.assert_called_once()
            db.ensure_connection.assert_called_once()
        self.assertEqual(write.call_count, 2)
        self.assertEqual(write.call_args_list[0], write.call_args_list[1])
        self.assertEqual(store.revision, 12)

    def test_paper_ledger_does_not_retry_tick_that_ages_during_reconnect(self):
        store = PaperStore("100")
        with (
            patch("backend.recorder.paper_store.connection") as db,
            patch("backend.recorder.paper_store.time.time", side_effect=[1001, 1003]),
            patch.object(store, "_commit_postgres", side_effect=OperationalError()) as write,
        ):
            db.vendor = "postgresql"
            db.in_atomic_block = False
            with self.assertRaises(OperationalError):
                store.commit({}, "order", 1000, {"close": 1100}, None, 1)
            db.ensure_connection.assert_called_once()
        write.assert_called_once()
