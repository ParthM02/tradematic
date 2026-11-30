from datetime import UTC, datetime

import pytest

from backend.recorder.paper_strategy import History, PaperEngine, initial_state, timestamp
from backend.recorder.paper_worker import consume_startup_backlog, maintain_paused_ledger
from frontend.strategy_language import compile_strategy
from frontend.strategy_runtime import indicator_value

SOURCE = """strategy "Paper test"
market prediction
assets BTC
contract_duration 15m
pyramiding false
max_orders_per_contract 1
when elapsed >= 1s and yes.ask <= 60c:
    buy yes 2 contracts limit 60c
"""


def market(start):
    return {
        "ticker": "KXBTC15M-TEST",
        "open_time": datetime.fromtimestamp(start, UTC).isoformat(),
        "close_time": datetime.fromtimestamp(start + 900, UTC).isoformat(),
        "floor_strike": 100,
    }


def book():
    return {
        "basic": {"symbol": "KXBTC15M-TEST"},
        "yes_bids": [{"price": "0.4", "size": "10"}],
        "no_bids": [{"price": "0.5", "size": "10"}],
    }


def send(engine, stream, kind, data, now):
    engine.process(stream, stream, kind, data, int(now * 1e9))


def test_feed_pause_can_expire_and_settle_without_reopening_execution():
    start = 1800000000
    end = start + 900
    state = initial_state("100")
    state["cash"] = "99.59"
    state["orders"] = [
        {"id": "pending", "ticker": "KXBTC15M-TEST", "status": "pending", "close": end},
        {
            "id": "filled",
            "ticker": "KXBTC15M-TEST",
            "status": "filled",
            "side": "yes",
            "quantity": 1,
            "cost": "0.41",
            "close": end,
        },
    ]
    events = []
    engine = PaperEngine(state, lambda _state, kind, *_args: events.append(kind))
    engine.pause()
    engine.ledger_online = False
    official = {"ticker": "KXBTC15M-TEST", "result": "yes"}
    maintain_paused_ledger(engine, end + 1, official)
    maintain_paused_ledger(engine, end + 2, official)

    assert events == ["expired", "settlement"]
    assert [order["status"] for order in engine.state["orders"]] == ["expired", "settled"]
    assert engine.state["cash"] == "100.59"
    assert not engine.allowed and not engine.ledger_online


def test_paper_signal_fills_only_on_later_quote_and_settles():
    events = []
    engine = PaperEngine(
        initial_state("100"),
        lambda state, kind, now, data, version, generation: events.append((kind, data)),
    )
    engine.set_strategy(compile_strategy(SOURCE), "version", 1)
    start = 1800000000
    send(engine, "markets", "market", market(start), start)
    send(
        engine,
        "coinbase",
        "ticker",
        {"product_id": "BTC-USD", "best_bid": "100", "best_ask": "101"},
        start + 1,
    )
    send(engine, "webull", "event-quote", book(), start + 2)
    assert engine.state["orders"][0]["status"] == "pending"
    send(engine, "webull", "event-quote", book(), start + 3)
    assert engine.state["orders"][0]["status"] == "filled"
    assert engine.state["cash"] == "98.98"
    send(engine, "webull", "event-quote", book(), start + 4)
    assert len(engine.state["orders"]) == 1
    send(
        engine,
        "settlements",
        "settlement",
        {"ticker": "KXBTC15M-TEST", "result": "yes"},
        start + 901,
    )
    assert engine.state["cash"] == "100.98"
    assert engine.state["orders"][0]["status"] == "settled"
    assert [kind for kind, _ in events] == ["risk_day", "order", "fill", "settlement"]


@pytest.mark.parametrize("write_fails", [False, True])
def test_quote_batches_fill_and_reentry(write_fails):
    engine = PaperEngine(initial_state("100"), lambda *_: None)
    engine.set_strategy(
        compile_strategy(SOURCE.replace("max_orders_per_contract 1", "")), "version", 1
    )
    start = 1800000000
    send(engine, "markets", "market", market(start), start)
    spot = {"product_id": "BTC-USD", "best_bid": "100", "best_ask": "101"}
    send(engine, "coinbase", "ticker", spot, start + 1)
    send(engine, "webull", "event-quote", book(), start + 2)
    batches = []

    def persist_batch(changes, version_id, generation):
        batches.append([change[1] for change in changes])
        assert (version_id, generation) == ("version", 1)
        if write_fails:
            raise RuntimeError("write failed")
        return changes[-1][0]

    event = ("webull", "webull", "event-quote", book(), (start + 3) * 10**9)
    if write_fails:
        with pytest.raises(RuntimeError, match="write failed"):
            engine.process_with_batch(event, persist_batch)
        assert [order["status"] for order in engine.state["orders"]] == ["pending"]
        assert engine.state["cash"] == "100"
    else:
        engine.process_with_batch(event, persist_batch)
        assert [order["status"] for order in engine.state["orders"]] == ["filled", "pending"]
        assert engine.state["cash"] == "98.98"
    assert batches == [["fill", "order"]]


def test_invalid_or_stale_quotes_do_not_create_orders():
    engine = PaperEngine(initial_state(), lambda *args: None)
    engine.set_strategy(compile_strategy(SOURCE), "version", 1)
    start = 1800000000
    send(engine, "markets", "market", market(start), start)
    send(
        engine,
        "coinbase",
        "ticker",
        {"product_id": "BTC-USD", "best_bid": "100", "best_ask": "101"},
        start + 1,
    )
    send(engine, "webull", "event-quote", book(), start + 12)
    assert not engine.state["orders"]


def test_pending_paper_order_survives_pause_and_fills_on_future_quote():
    engine = PaperEngine(initial_state("100"), lambda *args: None)
    engine.set_strategy(compile_strategy(SOURCE), "version", 1)
    start = 1800000000
    send(engine, "markets", "market", market(start), start)
    send(
        engine,
        "coinbase",
        "ticker",
        {"product_id": "BTC-USD", "best_bid": "100", "best_ask": "101"},
        start + 1,
    )
    send(engine, "webull", "event-quote", book(), start + 2)
    engine.pause()
    send(engine, "webull", "event-quote", book(), start + 3)
    assert engine.state["orders"][0]["status"] == "filled"
    assert not engine.allowed


def test_ledger_write_failure_does_not_create_in_memory_order():
    def persist(state, kind, *args):
        if kind == "order":
            raise RuntimeError("database unavailable")

    engine = PaperEngine(initial_state("100"), persist)
    engine.set_strategy(compile_strategy(SOURCE), "version", 1)
    start = 1800000000
    send(engine, "markets", "market", market(start), start)
    send(
        engine,
        "coinbase",
        "ticker",
        {"product_id": "BTC-USD", "best_bid": "100", "best_ask": "101"},
        start + 1,
    )
    with pytest.raises(RuntimeError):
        send(engine, "webull", "event-quote", book(), start + 2)
    assert engine.state["orders"] == []


def test_feed_loss_pauses_paper_strategy_without_cancelling_order():
    engine = PaperEngine(initial_state("100"), lambda *args: None)
    engine.set_strategy(compile_strategy(SOURCE), "version", 1)
    start = 1800000000
    send(engine, "markets", "market", market(start), start)
    send(
        engine,
        "coinbase",
        "ticker",
        {"product_id": "BTC-USD", "best_bid": "100", "best_ask": "101"},
        start + 1,
    )
    send(engine, "webull", "event-quote", book(), start + 2)
    with pytest.raises(ValueError, match="drops or an unrecognized notice"):
        send(engine, "webull", "notice", {"type": "1001", "drop": 1}, start + 3)
    assert not engine.allowed
    assert engine.state["orders"][0]["status"] == "pending"


def test_zero_drop_notice_keeps_quotes_and_strategy_active():
    engine = PaperEngine(initial_state("100"), lambda *args: None)
    engine.set_strategy(compile_strategy(SOURCE), "version", 1)
    start = 1800000000
    send(engine, "markets", "market", market(start), start)
    send(engine, "webull", "event-quote", book(), start + 1)
    send(
        engine, "webull", "notice", {"drop": 0, "rtt": 44, "sent": 10364, "type": "1001"}, start + 2
    )
    assert engine.allowed
    assert engine.markets["KXBTC15M-TEST"]["quote"] is not None


def test_startup_backlog_discards_quotes_without_trading_and_retains_market_metadata():
    writes = []
    engine = PaperEngine(initial_state("100"), lambda *args: writes.append(args))
    engine.set_strategy(compile_strategy(SOURCE), "version", 1)
    start = 1800000000
    assert consume_startup_backlog(
        engine, ("markets", "kalshi", "market", market(start), start * 10**9)
    )
    assert consume_startup_backlog(
        engine, ("webull", "webull", "event-quote", book(), (start + 1) * 10**9)
    )
    assert "KXBTC15M-TEST" in engine.markets
    assert "quote" not in engine.markets["KXBTC15M-TEST"]
    assert engine.allowed and engine.ledger_online and not writes
    assert not engine.state["orders"]


@pytest.mark.parametrize("status", ["pending", "filled"])
def test_startup_backlog_with_outstanding_orders_requires_review(status):
    state = initial_state("100")
    state["orders"] = [{"status": status}]
    engine = PaperEngine(state, lambda *args: None)
    assert not consume_startup_backlog(
        engine, ("webull", "webull", "event-quote", book(), 1800000000 * 10**9)
    )


def test_startup_backlog_does_not_ignore_webull_drop_notice():
    engine = PaperEngine(initial_state(), lambda *args: None)
    with pytest.raises(ValueError, match="unrecognized notice"):
        consume_startup_backlog(
            engine, ("webull", "webull", "notice", {"type": "1001", "drop": 2}, 1800000000 * 10**9)
        )


@pytest.mark.parametrize(
    "notice",
    [
        {},
        {"type": "1001"},
        {"type": "1001", "drop": False},
        {"type": "other", "drop": 0},
        {"type": "1001", "drop": -1},
    ],
)
def test_unknown_or_invalid_notices_pause(notice):
    engine = PaperEngine(initial_state("100"), lambda *args: None)
    engine.set_strategy(compile_strategy(SOURCE), "version", 1)
    with pytest.raises(ValueError, match="unrecognized notice"):
        send(engine, "webull", "notice", notice, 1800000000)
    assert not engine.allowed


def test_exposure_and_daily_loss_limits_are_enforced():
    engine = PaperEngine(initial_state("100"), lambda *args: None)
    engine.set_strategy(
        compile_strategy(SOURCE.replace("max_orders_per_contract 1", "max_exposure 1usd")),
        "version",
        1,
    )
    start = 1800000000
    send(engine, "markets", "market", market(start), start)
    send(
        engine,
        "coinbase",
        "ticker",
        {"product_id": "BTC-USD", "best_bid": "100", "best_ask": "101"},
        start + 1,
    )
    send(engine, "webull", "event-quote", book(), start + 2)
    assert not engine.state["orders"]
    engine.set_strategy(
        compile_strategy(SOURCE.replace("max_orders_per_contract 1", "max_daily_loss 0.1usd")),
        "version",
        2,
    )
    send(engine, "webull", "event-quote", book(), start + 3)
    send(engine, "webull", "event-quote", book(), start + 4)
    assert engine.state["orders"][0]["status"] == "filled"
    assert engine.state["daily_halted"]
    send(engine, "webull", "event-quote", book(), start + 5)
    assert len(engine.state["orders"]) == 1


def test_history_uses_each_feed_and_requires_current_minute():
    history = History()
    for t, price in [(10, 100), (70, 101), (130, 103)]:
        history.append("spot", t, {"spot.mid": price}, 180)
    assert history.indicator("sma", "spot.mid", 120, 130, 103) == pytest.approx(101.33333333333333)
    assert history.indicator("rsi", "spot.mid", 120, 130, 103) == 100
    assert history.indicator("rsi", "spot.mid", 120, 190, 103) is None
    assert timestamp("2026-11-30T12:00:00") is None


def test_percent_change_uses_same_causal_boundary_as_reference():
    history = History()
    for t, value in [(0, 100), (10, 101), (10, None), (20, 104), (30, 105)]:
        history.append("spot", t, {"spot.mid": value}, 300)
    expression = {"op": "field", "name": "spot.mid"}
    for now, window in [(30, 20), (30, 30), (30, 40), (31, 10)]:
        expected = indicator_value("percent_change", expression, window, now, 105, history.spot)
        actual = history.indicator("percent_change", "spot.mid", window, now, 105)
        assert actual == expected


def test_percent_change_does_not_scan_every_tick():
    class CountingFields(dict):
        reads = 0

        def get(self, key, default=None):
            type(self).reads += 1
            return super().get(key, default)

    history = History()
    for i in range(10000):
        history.spot.append((i, CountingFields({"spot.mid": 100 + i})))
    assert history.indicator("percent_change", "spot.mid", 5000, 9999, 10099) is not None
    assert CountingFields.reads <= 2


def test_expired_filled_position_without_fresh_mark_blocks_new_orders():
    state = initial_state("100")
    state["cash"] = "99.49"
    state["orders"] = [
        {
            "id": "old",
            "ticker": "KXBTC15M-OLD",
            "side": "yes",
            "quantity": 1,
            "status": "filled",
            "cost": "0.51",
            "last_mark": "0.4",
            "close": 1799999999,
        }
    ]
    engine = PaperEngine(state, lambda *args: None)
    engine.set_strategy(compile_strategy(SOURCE), "version", 1)
    start = 1800000000
    send(engine, "markets", "market", market(start), start)
    send(
        engine,
        "coinbase",
        "ticker",
        {"product_id": "BTC-USD", "best_bid": "100", "best_ask": "101"},
        start + 1,
    )
    send(engine, "webull", "event-quote", book(), start + 2)
    assert len(engine.state["orders"]) == 1
