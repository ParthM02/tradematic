import numpy as np
import pandas as pd
import pytest

from backend.research.hourly_ladder import (
    add_forecasts,
    select_entries,
    settlement_targets,
    simulate,
)


def test_each_expiry_has_one_training_target():
    rows = pd.DataFrame(
        {"asset": ["BTC", "BTC"], "close_ms": [3_600_000] * 2, "expiration_value": [101.0] * 2}
    )
    assert len(settlement_targets(rows)) == 1
    rows.loc[1, "expiration_value"] = 102.0
    with pytest.raises(ValueError, match="different expiration values"):
        settlement_targets(rows)


def test_spot_and_market_blend_stay_monotone_across_strikes():
    rows = pd.DataFrame(
        {
            "asset": ["BTC"] * 3,
            "close_ms": [3_600_000] * 3,
            "minutes_left": [30] * 3,
            "strike": [99.5, 100.0, 100.5],
            "midpoint": [0.7, 0.4, 0.5],
            "spot": [100.0] * 3,
            "price_scale": [0.005] * 3,
        }
    )
    scores = add_forecasts(rows, {("BTC", 30): (5, 0, 1)}, {("BTC", 30): (0, 1, 0.3)})
    assert scores.spot_distribution.iloc[1] == pytest.approx(0.5)
    assert scores.isotonic_midpoint.to_list() == pytest.approx([0.7, 0.45, 0.45])
    assert scores[["spot_distribution", "market_curve", "hybrid"]].diff().iloc[1:].le(0).all().all()


def test_first_checkpoint_locks_expiry_and_delayed_fill_respects_price_and_size():
    rows = pd.DataFrame(
        [
            ("small", "BTC", 3_600_000, 1_800_000, 0.61, 0.45, 5),
            ("largest", "BTC", 3_600_000, 1_800_000, 0.65, 0.46, 5),
            ("later", "BTC", 3_600_000, 2_700_000, 0.90, 0.44, 5),
            ("thin", "ETH", 3_600_000, 1_800_000, 0.70, 0.43, 0.5),
            ("filled", "SOL", 3_600_000, 1_800_000, 0.70, 0.43, 1),
        ],
        columns=[
            "ticker",
            "asset",
            "close_ms",
            "decision_ms",
            "hybrid",
            "yes_ask_delayed",
            "yes_ask_size_delayed",
        ],
    ).assign(
        yes_ask=0.45,
        no_ask=0.57,
        no_ask_delayed=0.57,
        no_ask_size_delayed=10,
        midpoint=0.44,
        spread=0.02,
        result="yes",
    )
    chosen = select_entries(rows, "hybrid")
    results = simulate(chosen, recorded=True, delayed=True).set_index("ticker")
    assert results.fill.to_dict() == {"filled": True, "thin": False, "largest": False}
    assert results.loc["filled", "net_pnl"] == pytest.approx(1 - 0.43 - 0.02)
    assert np.isnan(results.loc["largest", "net_pnl"])
