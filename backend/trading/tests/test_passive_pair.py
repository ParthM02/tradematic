from types import SimpleNamespace

import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("zstandard")


def test_trade_through_requires_a_whole_live_second_and_correct_aggressor():
    from backend.trading.passive_pair_replay import first_fill

    book = pd.DataFrame({"ts": [900], "recv": [920], "yes": [0.42], "no": [0.60]})
    trades = pd.DataFrame(
        {
            "ts": [1000, 2000, 3000, 4000, 5000],
            "received_ms": [1020, 2300, 3050, 4300, 5300],
            "taker": ["no", "no", "yes", "no", "no"],
            "yes_ticks": [3900, 4000, 3900, 3900, 3900],
        }
    )
    fill = first_fill(book, trades, "yes", True, 1100, 5000, 4000)
    assert (fill.time, fill.recognized, fill.source) == (5000, 5100, "trade_through")
    assert first_fill(book, trades, "yes", True, 1100, 4999, 4000) is None


def test_round_trip_and_single_leg_settlement_charge_different_fees():
    from backend.trading.passive_pair_replay import replay_market

    market = SimpleNamespace(
        ticker="fixture", asset="BTC", outcome=0, open_ms=0, known_ms=0, close_ms=900_000
    )
    book = pd.DataFrame(
        {
            "ts": [119_950],
            "recv": [119_970],
            "yes_bid": [0.40],
            "no_bid": [0.58],
            "yes": [0.42],
            "no": [0.60],
        }
    )
    trades = pd.DataFrame(
        {
            "ts": [123_000, 124_000, 125_000],
            "received_ms": [123_020, 124_020, 125_020],
            "taker": ["no", "yes", "yes"],
            "yes_ticks": [3900, 4600, 4600],
        }
    )
    completed = replay_market(market, book, trades, 2, 5, "cheaper")
    assert completed["exit_fill_ms"] == 126_000
    assert completed["status"] == "completed"
    assert completed["net_ticks"] == 100
    assert completed["fees_ticks"] == 400
    open_only = replay_market(market, book, trades.iloc[:2], 2, 5, "cheaper")
    assert open_only["status"] == "settled_open"
    assert open_only["net_ticks"] == -4200
    assert open_only["fees_ticks"] == 200
