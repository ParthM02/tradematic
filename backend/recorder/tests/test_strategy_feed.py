import queue
import threading

import pytest

from backend.recorder.paper_lock import runner_lock
from backend.recorder.paper_strategy import PaperEngine, initial_state
from backend.recorder.paper_worker import processing_error
from backend.recorder.records import iter_records
from backend.recorder.strategy_feed import StrategyFeed, StrategyWriter
from backend.recorder.writer import RecordWriter, hour_path
from frontend.strategy_language import compile_strategy


class Recorder:
    def __init__(self):
        self.records = []

    def write(self, *args):
        self.records.append(args)


def test_recorder_is_independent_of_bounded_strategy_queue():
    output, lost = queue.Queue(maxsize=1), threading.Event()
    recorder = Recorder()
    writer = StrategyWriter(recorder, StrategyFeed(output, lost))
    writer.write("coinbase", "coinbase", "ticker", {"product_id": "BTC-USD"}, 1)
    writer.write("webull", "webull", "event-quote", {"basic": {"symbol": "X"}}, 2)
    assert len(recorder.records) == 2
    assert lost.is_set()
    assert output.get_nowait()[0] == "coinbase"


def test_unrelated_records_do_not_consume_strategy_queue():
    output, lost = queue.Queue(maxsize=1), threading.Event()
    recorder = Recorder()
    writer = StrategyWriter(recorder, StrategyFeed(output, lost))
    writer.write("coinbase", "coinbase", "heartbeat", {}, 1)
    writer.write("health", "recorder", "health", {}, 2)
    assert len(recorder.records) == 2
    assert output.empty()
    assert not lost.is_set()


def test_paper_and_live_share_records_without_sharing_queue_loss():
    paper, live = queue.Queue(maxsize=1), queue.Queue(maxsize=2)
    paper_lost, live_lost = threading.Event(), threading.Event()
    recorder = Recorder()
    writer = StrategyWriter(
        recorder, StrategyFeed(paper, paper_lost), StrategyFeed(live, live_lost, "live")
    )
    writer.write("coinbase", "coinbase", "ticker", {}, 1)
    writer.write("webull", "webull", "event-quote", {}, 2)
    assert paper.get_nowait() == live.get_nowait()
    assert live.get_nowait()[0] == "webull"
    assert len(recorder.records) == 2
    assert paper_lost.is_set()
    assert not live_lost.is_set()


def test_paper_errors_report_known_causes_without_exposing_unknown_details():
    assert processing_error(ValueError("Out-of-order feed update; paper execution paused.")) == (
        "Out-of-order feed update; paper execution paused."
    )
    assert processing_error(ValueError("sensitive payload")) == (
        "Unexpected paper processing error (ValueError)."
    )


def test_one_local_runner_at_a_time(tmp_path):
    path = tmp_path / "runner.lock"
    with runner_lock(path), pytest.raises(BlockingIOError), runner_lock(path):
        pass
    with runner_lock(path):
        pass


def test_recorder_stream_drives_paper_without_changing_recorded_events(tmp_path):
    output, lost = queue.Queue(maxsize=10), threading.Event()
    recorder = RecordWriter(tmp_path, flush_seconds=0.01).start()
    writer = StrategyWriter(recorder, StrategyFeed(output, lost))
    source = """strategy "paper"
market prediction
assets BTC
contract_duration 15m
pyramiding false
max_orders_per_contract 1
when elapsed >= 1s and yes.ask <= 60c:
    buy yes 1 contracts limit 60c
"""
    engine = PaperEngine(initial_state("100"), lambda *args: None)
    engine.set_strategy(compile_strategy(source), "version", 1)
    start = 1800000000
    market = {
        "ticker": "KXBTC15M-T",
        "open_time": "2027-01-15T08:00:00Z",
        "close_time": "2027-01-15T08:15:00Z",
        "floor_strike": 100,
    }
    ticker = {"product_id": "BTC-USD", "best_bid": "100", "best_ask": "101"}
    book = {
        "basic": {"symbol": "KXBTC15M-T"},
        "yes_bids": [{"price": "0.4", "size": "10"}],
        "no_bids": [{"price": "0.5", "size": "10"}],
    }
    writer.write("markets", "kalshi", "market", market, start * 10**9)
    writer.write("coinbase", "coinbase", "ticker", ticker, (start + 1) * 10**9)
    writer.write("webull", "webull", "event-quote", book, (start + 2) * 10**9)
    writer.write("webull", "webull", "event-quote", book, (start + 3) * 10**9)
    while not output.empty():
        engine.process(*output.get_nowait())
    writer.close()
    assert not lost.is_set()
    assert engine.state["orders"][0]["status"] == "filled"
    records = list(iter_records(hour_path(tmp_path, "webull", (start + 2) * 10**9)))
    assert len(records) == 2
    assert all(record["data"] == book for record in records)
