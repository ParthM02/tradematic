import numpy as np
import pandas as pd

from backend.research.strike_bandit import replay


def candidate(ticker, time, won=np.nan, settlement=np.nan, capacity=1):
    return {
        "ticker": ticker,
        "asset": "BTC",
        "decision_ms": time,
        "close_ms": time + 100,
        "side": "yes",
        "won": won,
        "settlement_recv_ms": settlement,
        "forecaster_probability": 0.7,
        "yes_ask": 0.55,
        "no_ask": 0.47,
        "overshoot_bps": 1.1,
        "seconds_left": 120,
        "print_yes_capacity": capacity,
        "print_no_capacity": 1,
        "print_yes_price": 0.55,
        "print_no_price": 0.47,
    }


def test_chosen_trade_updates_only_after_settlement_receipt():
    data = pd.DataFrame(
        [
            candidate("A", 100, won=0, settlement=300),
            candidate("B", 299),
            candidate("C", 300),
            candidate("D", 301),
        ]
    )
    rows, updates = replay(data, "print", seed=0, exploration=0)
    assert updates.ticker.tolist() == ["A"]
    assert rows.updates_known.tolist() == [0, 0, 0, 1]
    assert rows.q_follow.iloc[-1] < rows.q_follow.iloc[0]
    np.testing.assert_allclose(rows.q_fade, rows.q_fade.iloc[0])
    np.testing.assert_allclose(updates.reward, [-0.57])


def test_unfilled_limit_feedback_waits_for_the_cancel_ack():
    data = pd.DataFrame(
        [
            candidate("A", 100, capacity=0),
            candidate("B", 2299),
            candidate("C", 2300),
            candidate("D", 2301),
        ]
    )
    rows, updates = replay(data, "print", seed=0, exploration=0)
    assert updates.received_ms.tolist() == [2300]
    assert updates.reward.tolist() == [0.0]
    assert rows.updates_known.tolist() == [0, 0, 0, 1]


def test_exploration_control_logs_the_same_random_actions_without_learning():
    data = pd.DataFrame(
        [candidate(str(i), 1000 * i, won=0, settlement=1000 * i + 200) for i in range(40)]
    )
    bandit, _ = replay(data, "print", seed=0, exploration=0.3)
    control, updates = replay(data, "print", seed=0, exploration=0.3, learn=False)
    assert control.explored.any()
    assert bandit.explored.equals(control.explored)
    assert bandit.loc[bandit.explored, "action"].equals(control.loc[control.explored, "action"])
    assert updates.empty and control.updates_known.eq(0).all()
