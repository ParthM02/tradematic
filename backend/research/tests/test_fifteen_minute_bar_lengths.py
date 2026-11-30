import numpy as np
import pandas as pd
import pytest

from backend.research.fifteen_minute_bar_lengths import bar_statistics, clocks_at
from backend.research.settlement_replay import MINUTE


def test_rolling_and_aligned_bars_respect_close_clock():
    t = np.array([65, 70, 73]) * MINUTE
    np.testing.assert_array_equal(clocks_at(t, "rolling", 15), t)
    np.testing.assert_array_equal(clocks_at(t, "aligned", 15), np.repeat(60 * MINUTE, 3))
    np.testing.assert_array_equal(clocks_at(t, "aligned", 5), np.array([65, 70, 70]) * MINUTE)


def test_bar_features_require_all_minutes_and_ignore_current_minute():
    prices = np.arange(100.0, 180.0)
    minute = pd.DataFrame(
        {
            "open": prices,
            "high": prices + 2,
            "low": prices - 1,
            "close": prices + 1,
            "volume": np.ones(len(prices)),
        },
        index=np.arange(len(prices)) * MINUTE,
    )
    clock = 73 * MINUTE
    observed = bar_statistics(minute, 5)
    assert observed.loc[clock, "volume_surprise"] == pytest.approx(np.log(2))
    modified = minute.copy()
    modified.loc[clock:, "close"] = 900
    pd.testing.assert_series_equal(observed.loc[clock], bar_statistics(modified, 5).loc[clock])
    minute.loc[70 * MINUTE] = np.nan
    assert bar_statistics(minute, 5).loc[clock].isna().all()
