from types import SimpleNamespace

import numpy as np
import pytest

from backend.research.subsecond_scalp import (
    Book,
    liquidate,
    maker_replay,
    reprice,
    sell_decision,
    taker_replay,
)


def stream(ts, recv, asks, bids):
    return Book(
        np.array(ts),
        np.array(recv),
        np.array([asks, 1 - np.array(bids)]),
        np.array([bids, 1 - np.array(asks)]),
        np.zeros(len(ts)),
    )


def test_marketable_order_uses_venue_time_and_keeps_failed_exits():
    m = SimpleNamespace(close_ms=5000)
    b = stream([900, 1050, 1250], [920, 1150, 1270], [0.50, 0.55, 0.54], [0.48, 0.53, 0.53])
    signals = (np.array([1000]), np.array([0]), np.array([0.50]))
    assert b.asof(1000, receipt=True) == 0
    assert taker_replay(m, b, signals, 250, 100)[0][-1] == "miss"
    assert liquidate(b, 0, 3000, 5000)[-1] == "settlement"


def test_subsecond_round_trip_obeys_latency_and_inventory():
    m = SimpleNamespace(close_ms=5000)
    b = stream(
        [950, 1090, 1290, 1340],
        [990, 1110, 1310, 1360],
        [0.51, 0.50, 0.56, 0.55],
        [0.49, 0.49, 0.53, 0.54],
    )
    signals = (np.array([1000, 1100]), np.array([0, 0]), np.array([0.51, 0.51]))
    rows = taker_replay(m, b, signals, 250, 100)
    assert len(rows) == 1
    assert rows[0][2:] == (1100, 0.50, 1350, 0.54, "sold")


def test_passive_bid_touch_does_not_fill_and_late_target_is_not_backdated():
    m = SimpleNamespace(close_ms=5000)
    orders = (np.array([1000]), np.array([0]), np.array([0.43]), np.array([0.49]))
    b = stream(
        [950, 1200, 1450, 1580, 1820],
        [980, 1240, 1500, 1620, 1850],
        [0.50, 0.43, 0.55, 0.48, 0.45],
        [0.4, 0.42, 0.52, 0.47, 0.44],
    )
    assert maker_replay(m, b, orders, 100)[0][-1] == "miss"
    b.ask[0, 1] = 0.42
    assert maker_replay(m, b, orders, 100)[0][2:] == (1200, 0.43, 1450, 0.49, "target")


def test_profit_exit_waits_for_signal_receipt_and_acknowledgement():
    b = stream([900, 1100, 1400], [930, 1150, 1500], [0.51, 0.60, 0.60], [0.49, 0.58, 0.58])
    assert sell_decision(b, 0, 0.50, 1200, 1750) == 1501
    assert sell_decision(b, 0, 0.50, 1200, 1450) == 1450


def test_projected_repricing_is_symmetric_and_expires_with_final_average():
    t = np.array([5.0, 60.0, 90.0])
    up = reprice(np.full(3, 0.4), 0.00015, t, 0.00008)
    down = reprice(np.full(3, 0.6), -0.00015, t, 0.00008)
    assert up == pytest.approx(-down)
    assert up[0] > 0 and reprice(np.array([0.4]), 0.00015, np.array([0.0]), 0.00008)[
        0
    ] == pytest.approx(0)
