import json
import queue
import threading
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch

from django.test import TestCase, override_settings
from django.utils import timezone

from backend.recorder.live_broker import (
    WebullBroker,
    collected_fees,
    order_observation,
    order_payload,
)
from backend.recorder.live_store import LiveStore
from backend.recorder.live_worker import LiveEngine, coordinate
from backend.recorder.reconcile_webull import SnapshotError, refresh_requested_observation
from frontend.models import Assignment, LiveOrder, LiveRunner, LiveSettlement
from frontend.strategy_language import compile_strategy

SOURCE = """strategy "Live workflow"
market prediction
assets BTC
contract_duration 15m
pyramiding false
max_orders_per_contract 1
max_exposure 2usd
when elapsed >= 1m:
    buy yes 1 contracts limit 60c
"""
TICKER = "KXBTC15M-TEST"
ACTION = {"side": "yes", "order_type": "limit", "limit_price": 0.6, "quantity": 1}


@override_settings(STRATEGY_ALLOW_SQLITE=True)
class LiveWorkflowTests(TestCase):
    def setUp(self):
        response = self.client.post(
            "/api/strategy/versions/",
            data=json.dumps({"source": SOURCE}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 201)
        from uuid import UUID

        self.version = UUID(response.json()["id"])
        self.store = LiveStore(self.version)
        self.store.bind("event-account")
        self.now = timezone.now()
        self.signal = (
            TICKER,
            (self.now + timedelta(minutes=2)).timestamp(),
            ACTION,
            self.now.timestamp(),
        )

    def request(self, *, enabled=True, mode="paper", **extra):
        return self.client.post(
            "/api/strategy/assignment/",
            data=json.dumps(
                {"version_id": str(self.version), "enabled": enabled, "mode": mode, **extra}
            ),
            content_type="application/json",
        )

    def intent(self, generation, artifact, fresh=lambda _: True):
        return self.store.intent(generation, self.signal, artifact, Decimal(100), Decimal(0), fresh)

    def test_activation_is_explicit_and_intents_are_fenced(self):
        self.assertEqual(self.request(mode="live").status_code, 409)
        self.store.heartbeat()
        self.assertEqual(self.request().status_code, 200)
        self.assertEqual(self.store.assignment(), (None, None))
        self.assertEqual(self.request(mode="live").status_code, 200)
        generation, artifact = self.store.assignment()
        self.assertIsNone(self.intent(generation, artifact, lambda _: False))
        order = self.intent(generation, artifact)
        self.assertEqual(order_payload(order)["time_in_force"], "GTC")
        self.assertIsNone(self.intent(generation, artifact))
        self.assertEqual(LiveOrder.objects.get().status, "submitting")

        self.assertEqual(self.request(enabled=False).status_code, 200)
        with self.assertRaisesMessage(SnapshotError, "live_assignment_changed"):
            self.intent(generation, artifact)

        contender = LiveStore(self.version)
        contender.bind("event-account")
        with self.assertRaisesMessage(SnapshotError, "another_live_runner_holds_lease"):
            contender.heartbeat()
        self.store.release()
        contender.heartbeat()
        with self.assertRaisesMessage(SnapshotError, "live_lease_lost"):
            self.store.report("active")

    def test_dashboard_switch_uses_current_version_and_fences_the_previous_mode(self):
        self.assertContains(self.client.get("/"), 'id="dashboard-live-toggle"')
        store = LiveStore(None)
        store.bind("event-account")
        store.heartbeat()
        paper = self.request().json()
        live = self.request(mode="live", expected_generation=paper["generation"])
        self.assertEqual(live.status_code, 200)
        generation, artifact = store.assignment()
        self.assertEqual(generation, live.json()["generation"])
        order = store.intent(
            generation, self.signal, artifact, Decimal(100), Decimal(0), lambda _: True
        )
        self.assertEqual(order.version_id, self.version)
        self.assertEqual(self.request(expected_generation=paper["generation"]).status_code, 409)
        self.assertEqual(self.request(expected_generation=generation).status_code, 200)
        self.assertEqual(store.assignment(), (None, None))
        self.assertEqual(Assignment.objects.get().requested_version_id, self.version)
        with self.assertRaisesMessage(SnapshotError, "live_assignment_changed"):
            store.intent(
                generation, self.signal, artifact, Decimal(100), Decimal(0), lambda _: True
            )
        self.assertEqual(LiveOrder.objects.count(), 1)

    def test_dashboard_live_mode_returns_live_activity_even_when_paused(self):
        self.store.heartbeat()
        self.request(mode="live")
        generation, artifact = self.store.assignment()
        order = self.intent(generation, artifact)
        self.store.record_broker_state(
            {order.client_id: ("PARTIALLY_FILLED", "broker-id", Decimal("0.25"), Decimal("0.55"))},
            [("credit", TICKER, Decimal(2), self.now)],
        )
        self.request(enabled=False)
        data = self.client.get("/api/runner/status/?dashboard=1").json()
        activity = data["live_activity"]
        self.assertEqual(data["requested"]["mode"], "live")
        self.assertFalse(data["requested"]["enabled"])
        self.assertIsNone(data["paper"])
        self.assertEqual(Decimal(activity["filled_contracts"]), Decimal("0.25"))
        self.assertEqual(Decimal(activity["open_contracts"]), Decimal("0.25"))
        self.assertEqual(activity["working_orders"], 1)
        self.assertEqual(Decimal(activity["realized_pnl"]), 0)
        self.assertEqual(Decimal(activity["net_realized_pnl"]), 0)
        self.assertIsNone(activity["orders"][0]["realized_pnl"])
        self.assertEqual(activity["orders"][0]["strategy_name"], "Live workflow")
        self.assertEqual(activity["settlements"][0]["ticker"], TICKER)
        self.assertEqual(Decimal(activity["settlements"][0]["amount"]), Decimal(2))
        self.request()
        self.assertNotIn("live_activity", self.client.get("/api/runner/status/?dashboard=1").json())

    def test_dashboard_reconciliation_queues_once_and_reports_the_fresh_observation(self):
        url = "/api/broker/reconciliation/refresh/"
        self.assertEqual(self.client.post(url).status_code, 409)
        self.store.heartbeat()
        self.assertEqual(self.client.post(url, REMOTE_ADDR="10.0.0.1").status_code, 403)
        self.assertEqual(self.client.post(url).status_code, 202)
        self.assertTrue(self.client.post(url).json()["pending"])
        self.assertTrue(self.client.get(url).json()["pending"])
        broker = SimpleNamespace(client=object(), account="event-account")
        snapshot = {"open_orders": []}
        with patch(
            "backend.recorder.reconcile_webull.collect",
            return_value=(
                "needs_review",
                snapshot,
                {"fills": "individual_us_executions_unverified"},
            ),
        ) as collect:
            refresh_requested_observation(broker)
            refresh_requested_observation(broker)
        collect.assert_called_once_with(broker.client, broker.account)
        result = self.client.get(url).json()
        self.assertFalse(result["pending"])
        self.assertIsNotNone(result["observed_at"])
        self.assertEqual(result["status"], "needs_review")
        self.store.report("needs_review", "invalid_settlement_symbol")
        response = self.client.get("/broker-reconciliation/")
        self.assertContains(response, "Live runner")
        self.assertContains(response, "invalid_settlement_symbol")
        self.assertNotContains(response, "Needs_Review")
        self.assertNotContains(response, "<h2>Prod</h2>", html=True)
        self.assertNotContains(response, "individual_us_executions_unverified")
        self.assertEqual(self.client.post(url).status_code, 202)

    def test_cumulative_fill_and_cash_activity_reconcile_once(self):
        self.store.heartbeat()
        self.request(mode="live")
        generation, artifact = self.store.assignment()
        order = self.intent(generation, artifact)
        row = {
            "order_id": "broker-order",
            "symbol": TICKER,
            "event_outcome": "yes",
            "total_quantity": "1",
            "filled_quantity": "0.5",
            "filled_price": "0.55",
            "status": "PARTIALLY_FILLED",
        }
        partial = order_observation(row, order)
        activity = ("stable-activity", TICKER, Decimal(2), self.now)
        self.store.record_broker_state({order.client_id: partial}, [activity])
        self.store.record_broker_state({order.client_id: partial}, [activity])
        order.refresh_from_db()
        self.assertEqual(order.filled_quantity, Decimal("0.5"))
        self.assertEqual(LiveSettlement.objects.count(), 1)
        status = self.client.get("/api/runner/status/").json()
        self.assertEqual(status["requested"]["mode"], "live")
        self.assertTrue(status["live"]["armed"])
        self.assertContains(self.client.get("/broker-reconciliation/"), TICKER)
        with self.assertRaisesMessage(SnapshotError, "inconsistent_cumulative_fill"):
            order_observation({**row, "filled_quantity": "0.4"}, order)

        balances = {"buying_power": "3.00"}
        opens = [{"client_order_id": order.client_id}]
        with self.assertRaisesMessage(SnapshotError, "positions_conflict_with_cumulative_fills"):
            self.store.projection(opens, [], balances, self.now)
        positions = [
            {
                "ticker": TICKER,
                "side": "yes",
                "status": "filled",
                "quantity": Decimal("0.5"),
                "cost": Decimal("0.275"),
            }
        ]
        projected, funds, exposure = self.store.projection(opens, positions, balances, self.now)
        self.assertEqual(projected[1]["status"], "pending")
        self.assertEqual(exposure, Decimal("0.625"))
        self.assertEqual(funds, Decimal(3))

    def test_official_market_result_settles_losing_fill_without_a_cash_credit(self):
        self.store.heartbeat()
        self.request(mode="live")
        generation, artifact = self.store.assignment()
        order = self.intent(generation, artifact)
        self.store.record_broker_state(
            {order.client_id: ("FILLED", "broker-order", Decimal(1), Decimal("0.55"))},
            [],
        )
        activity = self.client.get("/api/runner/status/?dashboard=1").json()["live_activity"]
        self.assertEqual(Decimal(activity["open_contracts"]), 1)
        self.assertEqual(activity["working_orders"], 0)
        settled = order.expires_at + timedelta(seconds=5)
        self.assertEqual(self.store.unresolved_settlement_tickers(settled), [TICKER])
        self.store.record_market_results([(TICKER, "no", settled)])
        self.store.record_market_results([(TICKER, "no", settled)])
        order.refresh_from_db()
        self.assertEqual(order.settlement_outcome, "no")
        self.assertEqual(order.gross_payout, 0)
        self.assertEqual(self.store.unresolved_settlement_tickers(settled), [])
        self.assertFalse(LiveSettlement.objects.exists())
        self.assertContains(self.client.get("/broker-reconciliation/"), "$0.00")
        activity = self.client.get("/api/runner/status/?dashboard=1").json()["live_activity"]
        self.assertEqual(activity["orders"][0]["settlement_outcome"], "no")
        self.assertTrue(activity["orders"][0]["settled_at"])
        self.assertEqual(Decimal(activity["open_contracts"]), 0)
        self.assertEqual(Decimal(activity["realized_pnl"]), Decimal("-0.55"))

        winner = LiveOrder.objects.create(
            client_id="winning-order",
            version_id=self.version,
            generation=generation,
            ticker=TICKER,
            side="no",
            quantity=1,
            filled_quantity=Decimal("0.5"),
            filled_price=Decimal("0.60"),
            status="CANCELLED",
            expires_at=order.expires_at,
            settlement_outcome="no",
            settled_at=settled,
        )
        activity = self.client.get("/api/runner/status/?dashboard=1").json()["live_activity"]
        winner_row = next(row for row in activity["orders"] if row["status"] == winner.status)
        self.assertEqual(Decimal(winner_row["realized_pnl"]), Decimal("0.20"))
        self.assertEqual(Decimal(activity["realized_pnl"]), Decimal("-0.35"))
        self.assertIsNone(activity["net_realized_pnl"])
        self.assertEqual(activity["missing_fee_orders"], 2)

        fees = collected_fees(
            {
                "commission": {"actual_commission": "0.01", "receivable_commission": "0.02"},
                "fees": [
                    {"type": "EXCHANGE_FEE", "actual_value": "0.01", "receivable_value": "0.03"}
                ],
            }
        )
        self.assertEqual(fees, Decimal("0.02"))
        candidate = self.store.order_needing_fees(settled)
        self.store.record_fees(candidate, fees)
        next_order = self.store.order_needing_fees(settled)
        self.assertNotEqual(candidate.pk, next_order.pk)
        self.store.record_fees(next_order, fees)
        activity = self.client.get("/api/runner/status/?dashboard=1").json()["live_activity"]
        self.assertEqual(activity["missing_fee_orders"], 0)
        self.assertEqual(Decimal(activity["net_realized_pnl"]), Decimal("-0.39"))
        self.assertIsNone(self.store.order_needing_fees(settled))

    def test_incomplete_fee_breakdown_does_not_count_as_zero(self):
        with self.assertRaises(SnapshotError):
            collected_fees({"commission": {"actual_commission": "0.00"}})
        self.assertEqual(
            collected_fees({"commission": {"actual_commission": "0.00"}, "fees": []}), 0
        )

    def test_settlement_credits_skip_invalid_symbols_and_keep_valid_rows(self):
        broker = WebullBroker.__new__(WebullBroker)
        broker.account = "event-account"
        broker.client = SimpleNamespace(activity=SimpleNamespace(list_activities=lambda: None))
        now = self.now.replace(microsecond=0)
        valid = {
            "activity_type": "EC_SETTLEMENT",
            "id": "valid-credit",
            "symbol": TICKER,
            "currency": "USD",
            "biz_time": now.isoformat(),
            "net_amount": "1.20",
        }
        rows = [{**valid, "id": "invalid-credit", "symbol": None}, valid]
        with (
            patch("backend.recorder.live_broker.pages", return_value=rows),
            self.assertLogs("recorder.live", level="WARNING") as logs,
        ):
            self.assertEqual(
                list(broker.settlements(now)), [("valid-credit", TICKER, Decimal("1.20"), now)]
            )
        self.assertIn("Skipped 1 Webull settlement activities", logs.output[0])

    def test_reconciliation_timestamps_render_in_utc_under_a_local_timezone(self):
        self.store.heartbeat()
        self.request(mode="live")
        generation, artifact = self.store.assignment()
        order = self.intent(generation, artifact)
        submitted = datetime(2026, 12, 1, 3, 55, 0, tzinfo=UTC)
        paid = datetime(2026, 12, 1, 4, 0, 6, tzinfo=UTC)
        LiveOrder.objects.filter(pk=order.pk).update(submitted_at=submitted)
        self.store.record_broker_state({}, [("credit-utc", TICKER, Decimal(1), paid)])
        with timezone.override("America/Chicago"):
            response = self.client.get("/broker-reconciliation/")
        self.assertContains(response, "2026-12-01 03:55:00")
        self.assertContains(response, "2026-12-01 04:00:06")
        self.assertNotContains(response, "2026-11-30 21:55:00")

    def test_daily_loss_latch_survives_lease_transfer(self):
        self.store.heartbeat()
        self.assertFalse(self.store.mark_risk(Decimal(20), 1))
        self.assertTrue(self.store.mark_risk(Decimal(19), 1))
        self.store.release()
        recovered = LiveStore(self.version)
        recovered.bind("event-account")
        recovered.heartbeat()
        self.assertTrue(recovered.mark_risk(Decimal(21), 1))
        self.assertTrue(LiveRunner.objects.get().daily_halted)
        self.assertFalse(Assignment.objects.filter(enabled=True).exists())

    def test_market_payload_and_live_signal_handoff(self):
        payload = order_payload(
            SimpleNamespace(
                client_id="id",
                ticker=TICKER,
                quantity=2,
                side="no",
                limit_price=None,
            )
        )
        self.assertEqual(payload["event_trade_mode"], "TRADE_IN_CONTRACT")
        self.assertEqual(payload["time_in_force"], "FOK")

        pending = queue.Queue(maxsize=1)
        inhibited = threading.Event()
        engine = LiveEngine(pending, inhibited)
        engine.load_projection(1, compile_strategy(SOURCE), [], Decimal(5), Decimal(5), set())
        engine.place(TICKER, {"close": 100, "quote_at": 98}, ACTION, 99)
        engine.place(TICKER, {"close": 100, "quote_at": 99}, ACTION, 99)
        self.assertEqual(pending.get_nowait(), (TICKER, 100, ACTION, 98))
        self.assertTrue(pending.empty())
        self.assertEqual(engine.state["orders"], [])

    def test_coordinator_reconciles_an_uncertain_send_without_resubmitting(self):
        self.store.heartbeat()
        self.request(mode="live")
        self.store.release()
        pending = queue.Queue()
        pending.put(self.signal)
        stop, lost, feed_ready = threading.Event(), threading.Event(), threading.Event()
        feed_ready.set()
        submitted = []

        def submit(order):
            submitted.append(order.client_id)
            self.assertEqual(LiveOrder.objects.get(pk=order.pk).status, "submitting")
            return {"error": "request_failed"}

        def order_detail(order):
            self.assertEqual(order.client_id, submitted[0])
            stop.set()
            return "FILLED", "broker-id", Decimal(1), Decimal("0.55")

        broker = SimpleNamespace(
            account="event-account",
            open_orders=list,
            balances=lambda: {"buying_power": "25", "market_value": "0", "net_liquidation": None},
            positions=lambda: (
                [
                    {
                        "ticker": TICKER,
                        "side": "yes",
                        "status": "filled",
                        "quantity": Decimal(1),
                        "cost": Decimal("0.55"),
                        "position_only": True,
                    }
                ]
                if submitted
                else []
            ),
            settlements=lambda _: [],
            submit=submit,
            order=order_detail,
        )
        with patch("backend.recorder.live_broker.WebullBroker", return_value=broker):
            # Force a bounded exit even if a regression stops the fake order from being observed.
            timer = threading.Timer(1, stop.set)
            timer.start()
            try:
                coordinate(pending, queue.Queue(), stop, lost, feed_ready, 900, str(self.version))
            finally:
                timer.cancel()
        self.assertEqual(len(submitted), 1)
        order = LiveOrder.objects.get()
        self.assertEqual((order.status, order.filled_quantity), ("FILLED", Decimal(1)))

    def test_cash_activity_failure_does_not_skip_live_account_checks(self):
        self.store.heartbeat()
        self.request(mode="live")
        self.store.release()
        stop, lost, feed_ready = threading.Event(), threading.Event(), threading.Event()
        feed_ready.set()

        def balances():
            stop.set()
            return {"buying_power": "25", "net_liquidation": "25"}

        def settlements(_):
            raise SnapshotError("http_401")

        broker = SimpleNamespace(
            account="event-account",
            balances=balances,
            settlements=settlements,
            positions=list,
            open_orders=list,
        )
        reports = queue.SimpleQueue()
        with (
            patch("backend.recorder.live_broker.WebullBroker", return_value=broker),
            self.assertLogs("recorder.live", level="WARNING") as logs,
        ):
            timer = threading.Timer(1, stop.set)
            timer.start()
            try:
                coordinate(queue.Queue(), reports, stop, lost, feed_ready, 60, str(self.version))
            finally:
                timer.cancel()
        self.assertIn("Webull settlement credits will be retried (http_401)", logs.output[0])
        self.assertIsNone(reports.get_nowait())
        self.assertIsNotNone(reports.get_nowait())
