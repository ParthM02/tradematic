import pandas as pd
import pytest

from backend.research.fifteen_minute_signal import decisions, select, settle


def test_signal_features_use_earlier_quotes_and_fill_costs_are_separate():
    panel = pd.DataFrame(
        {
            "ticker": ["btc"] * 3,
            "asset": ["BTC"] * 3,
            "open_ms": [0] * 3,
            "minutes_left": [6, 5, 2],
            "midpoint": [0.55, 0.60, 0.80],
            "spread": [0.02] * 3,
            "book_logit": [0.2, 0.4, 1.4],
            "spot_z": [0.2, 0.3, 1.0],
            "yes_ask": [0.56, 0.61, 0.81],
            "no_ask": [0.46, 0.41, 0.21],
            "yes_ask_delayed": [0.58, 0.55, 0.78],
            "no_ask_delayed": [0.44, 0.47, 0.25],
            "result": ["yes"] * 3,
        }
    )
    first = decisions(panel).query("side == 1 and minutes_left == 5")
    changed = panel.copy()
    changed.loc[2, "book_logit"] = -10
    changed["result"] = "no"
    alternate = decisions(changed).query("side == 1 and minutes_left == 5")
    assert first.book_move1.item() == pytest.approx(0.2)
    assert first.book_move1.item() == alternate.book_move1.item()
    assert first.lag_gap.item() == alternate.lag_gap.item()
    action = settle(first, "next_minute")
    assert action.pnl_at_limit.item() == pytest.approx(0.37)
    assert action.pnl.item() == pytest.approx(0.43)


def test_trade_gate_and_first_attempt_use_only_predicted_net():
    rows = pd.DataFrame(
        {
            "ticker": ["a", "a", "a", "b"],
            "decision_ms": [2, 1, 1, 1],
            "score": [0.4, 0.1, 0.2, 0.4],
            "edge": [0.4, 0.1, 0.2, -0.1],
            "p_fill": [0.9] * 4,
            "side": [1, 1, -1, 1],
        }
    )
    selected = select(rows, 0)
    assert selected.ticker.tolist() == ["a"]
    assert selected.side.item() == -1
