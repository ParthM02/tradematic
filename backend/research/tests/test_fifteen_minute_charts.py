import numpy as np
import pandas as pd
import pytest

from backend.research.fifteen_minute_charts import COUNT, candles, chart_shape, chart_window
from backend.research.settlement_replay import MINUTE


def test_chart_uses_twenty_distinct_completed_bars():
    levels = np.arange(1.0, 90.0)
    source = pd.DataFrame(
        {
            "open": levels,
            "high": levels + 1,
            "low": levels - 0.5,
            "close": levels + 0.5,
            "volume": np.ones(len(levels)),
        },
        index=np.arange(len(levels)) * MINUTE,
    )
    end = np.array([60 * MINUTE])
    chart = chart_window(candles(source, 3), end, 3)
    assert chart.shape == (1, COUNT, 5)
    assert chart[0, 0, 0] == 1
    assert chart[0, -1, 3] == 60.5
    assert chart[0, -1, 4] == 3
    updated = source.copy()
    updated.loc[end.item() :, "close"] = 900
    np.testing.assert_array_equal(chart, chart_window(candles(updated, 3), end, 3))


def test_chart_shape_detects_trend_and_support_break_and_requires_full_window():
    p = np.arange(COUNT, dtype=float)
    up = np.stack([p, p + 1, p - 0.5, p + 0.5, np.ones(COUNT)], axis=-1)
    down = up.copy()
    down[:, :4] = 100 - up[:, [0, 2, 1, 3]]
    incomplete = up.copy()
    incomplete[8, 3] = np.nan
    features, raw, ready = chart_shape(np.stack([up, down, incomplete]))
    assert ready.tolist() == [True, True, False]
    assert raw.shape == (3, 80)
    assert features["trend_fit"][:2] == pytest.approx([1, 1])
    assert features["breakout"][0] > 0 > features["breakout"][1]
    assert features["trend"][0] == pytest.approx(-features["trend"][1])
    assert np.isnan(features["trend"][2])
