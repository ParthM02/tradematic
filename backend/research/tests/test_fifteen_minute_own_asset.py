import numpy as np
import pandas as pd
import pytest

from backend.research.fifteen_minute_own_asset import FLOW, PATH, VOL, expand_features, trade_bars
from backend.research.settlement_replay import MINUTE


def test_trade_bars_deduplicate_and_exclude_late_trades():
    ticks = pd.DataFrame(
        [
            (101, 200, 10, 2, 1),
            (101, 201, 10, 2, 1),
            (200, 300, 12, 3, 2),
            (300, MINUTE, 50, 9, 3),
        ],
        columns=["ts", "recv", "price", "size", "trade_id"],
    ).assign(asset="BTC")
    row = trade_bars(ticks).iloc[0]
    assert row.open == 10
    assert row.high == row.close == 12
    assert row.volume == 5


def test_own_asset_features_ignore_active_and_future_minute():
    closes = np.linspace(100, 108, 80)
    tape = pd.DataFrame(
        {
            "start_ms": np.arange(80) * MINUTE,
            "open": closes - 0.02,
            "close": closes,
            "high": closes + 0.02,
            "low": closes - 0.04,
            "volume": np.arange(80) + 10.0,
        },
    )
    states = pd.DataFrame(
        {"decision_ms": [75 * MINUTE], "open_ms": [70 * MINUTE], "minutes_left": [10]}
    )
    original = expand_features(states, tape)
    assert original.path_efficiency.item() == pytest.approx(1)
    modified = tape.copy()
    modified.loc[75:, "volume"] = 9999
    modified.loc[75:, "close"] = 400
    later = expand_features(states, modified)
    pd.testing.assert_frame_equal(original[[*PATH, *VOL, *FLOW]], later[[*PATH, *VOL, *FLOW]])
