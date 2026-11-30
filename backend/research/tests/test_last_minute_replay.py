import numpy as np
import pandas as pd
import pytest

from backend.research.last_minute_replay import SECOND, second_mids, spot_estimates


def test_second_mids_uses_strict_receive_clock_and_rejects_stale_updates():
    ticks = pd.DataFrame(
        [
            (100, 101, 99, 101),
            (999, 1_000, 101, 103),
            (500, 1_500, 97, 99),  # old update arriving out of order
            (5_900, 5_950, 104, 106),
        ],
        columns=["ts", "recv", "bid", "ask"],
    )
    mids = second_mids(ticks)
    assert mids.loc[1_000] == 100
    assert mids.loc[2_000] == 102
    assert mids.loc[3_000:5_000].isna().all()


def test_partial_average_uses_observed_window_and_ignores_later_prices():
    mids = pd.Series(100.0, index=np.arange(1, 501) * SECOND)
    mids.loc[356 * SECOND : 399 * SECOND] = 101
    mids.loc[400 * SECOND] = 103
    rows = pd.DataFrame(
        {"open_ms": [100 * SECOND], "decision_ms": [400 * SECOND], "seconds_left": [15]}
    )
    estimated = spot_estimates(rows, mids).iloc[0]
    expected = (44 * 101 + 16 * 103) / 60
    assert estimated.spot_z / estimated.snapshot_z == pytest.approx((expected - 100) / 3)
    mids.loc[401 * SECOND :] = 150
    pd.testing.assert_series_equal(spot_estimates(rows, mids).iloc[0], estimated)
    mids.loc[380 * SECOND] = np.nan
    assert spot_estimates(rows, mids).isna().all().all()
