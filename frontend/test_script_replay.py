from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pandas as pd
import pytest

from frontend.script_replay import run
from frontend.strategy_language import compile_strategy


def test_script_replay_fills_on_next_minute_and_settles():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    epoch = int(start.timestamp() * 1000)
    ticker = "KXBTC15M-EXAMPLE"
    markets = pd.DataFrame(
        [
            {
                "ticker": ticker,
                "open_time": start.isoformat(),
                "close_time": (start + timedelta(minutes=15)).isoformat(),
                "recv": epoch,
            }
        ]
    )
    settlements = pd.DataFrame([{"ticker": ticker, "result": "yes"}])
    quotes = pd.DataFrame(
        [
            {
                "symbol": ticker,
                "recv": epoch + i * 60000,
                "yes_bid": 0.3,
                "no_bid": 0.6,
                "yes_bid_sz": 10.0,
                "no_bid_sz": 10.0,
            }
            for i in range(15)
        ]
    )
    spot = pd.DataFrame(
        [
            {"product": "BTC-USD", "recv": epoch + i * 60000 - 1000, "bid": 100.0, "ask": 100.0}
            for i in range(-20, 16)
        ]
    )

    def read(name, columns, filters=None, sources=None):
        return {
            "markets": markets,
            "settlements": settlements,
            "wb_quote": quotes,
            "cb_ticker": spot,
        }[name].copy()

    template = """strategy "test"
market prediction
assets BTC
contract_duration 15m
pyramiding false
when elapsed >= {minute}m and rsi(spot.mid, 2m) == 50:
    buy yes 1 contracts market
"""
    with (
        patch("frontend.script_replay.read_parts", side_effect=read),
        patch("frontend.script_replay.recorded_strikes", return_value={ticker: (100, epoch)}),
        patch("frontend.script_replay.sources_for", return_value=[]),
    ):
        result = run(
            compile_strategy(template.format(minute=13)), start, start + timedelta(days=1), 1000, 1
        )
        assert result["trades"] == 1
        assert result["points"][-1]["equity"] == pytest.approx(1000.59)
        no_time_to_fill = run(
            compile_strategy(template.format(minute=14)), start, start + timedelta(days=1), 1000, 1
        )
        assert no_time_to_fill["trades"] == 0
