import numpy as np
import pandas as pd

from backend.research.strike_online import FEATURES, OnlineStrike, miss_multiplier, replay


def crossing(ticker, clock, close, received, won):
    return {
        "ticker": ticker,
        "asset": "BTC",
        "decision_ms": clock,
        "close_ms": close,
        "settlement_recv_ms": received,
        "side": "yes",
        "won": won,
        "book_same_side": 0.5,
        "yes_ask": 0.51,
        "no_ask": 0.51,
        "seconds_left": 120,
        "overshoot_bps": 1.0,
        "settlement_margin_in_volatility": 0.0,
        "spike_in_volatility": 0.0,
        "prior_trend_in_volatility": 0.0,
        "print_yes_price": 0.51,
        "print_no_price": 0.51,
        "print_yes_capacity": 1,
        "print_no_capacity": 1,
    }


def test_learning_rewards_correct_forecast_and_penalizes_wrong_forecast():
    x = np.ones(len(FEATURES))
    won = OnlineStrike()
    lost = OnlineStrike()
    won.learn(x, "BTC", 0.6, 1)
    lost.learn(x, "BTC", 0.6, 0)
    assert won.predict(0.6, x, "BTC") > 0.6 > lost.predict(0.6, x, "BTC")


def test_repeated_crossings_learn_once_and_only_after_settlement_receipt():
    rows = pd.DataFrame(
        [
            crossing("A", 100, 180, 250, 1),
            crossing("A", 140, 180, 250, 1),
            crossing("B", 220, 270, 280, 0),
            crossing("C", 250, 270, 290, 0),
            crossing("D", 251, 280, 300, 1),
        ]
    )
    records, updates, _ = replay(rows, "print", "shadow")
    np.testing.assert_array_equal(records.updates_before_decision, [0, 0, 0, 0, 1])
    np.testing.assert_allclose(records.online_probability.iloc[:4], 0.5)
    assert records.online_probability.iloc[4] > 0.5
    assert updates.ticker.tolist() == ["A", "B", "C", "D"]
    assert records.last_update_ms.iloc[4] == 250


def test_unresolved_outcome_does_not_update_weights():
    rows = pd.DataFrame(
        [
            crossing("A", 100, 180, np.nan, np.nan),
            crossing("B", 300, 380, 400, 1),
        ]
    )
    records, updates, _ = replay(rows, "print", "shadow")
    np.testing.assert_allclose(records.online_probability, [0.5, 0.5])
    assert updates.ticker.tolist() == ["B"]


def test_fill_feedback_uses_later_filled_forecast_after_warmup(monkeypatch):
    monkeypatch.setattr("backend.research.strike_online.FILL_MODE_WARMUP", 1)
    late = crossing("B", 300, 380, 450, 1) | {"yes_ask": 0.49, "print_yes_price": 0.49}
    rows = pd.DataFrame(
        [
            crossing("A", 100, 180, 250, 1),
            crossing("B", 200, 380, 450, 1),
            crossing("C", 240, 260, 280, 0),
            late,
        ]
    )
    records, updates, _ = replay(rows, "print", "fills_after_warmup", edge_gate=0)
    assert records.units.tolist() == [0, 0, 0, 1]
    assert updates.ticker.tolist() == ["A", "B"]
    assert updates.decision_ms.tolist() == [100, 300]


def test_separate_learner_updates_only_the_settled_coin():
    model = OnlineStrike(separate=True)
    features = np.ones(len(FEATURES))
    model.learn(features, "BTC", 0.65, 0)
    assert model.predict(0.65, features, "BTC") < 0.65
    np.testing.assert_allclose(model.predict(0.65, features, "ETH"), 0.65)
    np.testing.assert_allclose(model.predict(0.65, features, "SOL"), 0.65)


def test_miss_weight_applies_to_intended_order_size_at_settlement():
    draft = crossing("B", 300, 400, 450, 0) | {
        "yes_ask": 0.35,
        "print_yes_price": np.nan,
        "print_yes_capacity": 0,
    }
    rows = pd.DataFrame(
        [
            crossing("A", 100, 180, 250, 1),
            draft,
            crossing("C", 430, 480, 500, 1),
            crossing("D", 451, 480, 510, 1),
        ]
    )
    decisions, updates, _ = replay(
        rows, "print", "orders_and_shadow", separate=True, miss_weighting="size"
    )
    assert decisions.loc[1, "desired"] == 3 and decisions.loc[1, "units"] == 0
    assert updates.loc[updates.ticker.eq("B"), "update_weight"].item() == 3
    assert decisions.online_probability.iloc[2] > 0.5 > decisions.online_probability.iloc[3]
    assert miss_multiplier("size", 1, 5, 0.9) == 1
    assert miss_multiplier("confidence", 1, 5, 0.9) == 1
    assert miss_multiplier("confidence", 0, 1, 0.75) == 3
