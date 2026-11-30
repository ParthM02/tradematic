import numpy as np
import pandas as pd
import pytest

from backend.trading.data.minute import ASSETS, MINUTE, WINDOW, MinuteSource
from backend.trading.features.panel import QUOTES, build_panel


@pytest.fixture
def source():
    start = 1_800_000_000
    starts = start + np.arange(3) * WINDOW * MINUTE
    spot, markets, candles = {}, {}, {}
    index = pd.Index(np.arange(start - 500 * MINUTE, start + 45 * MINUTE, MINUTE))
    for i, asset in enumerate(ASSETS):
        spot[asset] = pd.DataFrame(
            {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 10.0}, index=index
        )
        markets[asset] = pd.DataFrame(
            {
                "strike": [99.0, 100.0, 101.0],
                "outcome": [int(i != 1), int(i == 1), 1],
                "ticker": [f"{asset}-{s}" for s in starts],
            },
            index=starts,
        )
        candles[asset] = pd.DataFrame(
            np.tile([0.40, 0.50, 0.50, 0.60], (45, 1)),
            columns=QUOTES,
            index=index[-45:],
        ).assign(last_price=0.45, volume=100.0)
    return MinuteSource(spot, markets, candles, starts, {})


@pytest.fixture
def panel(source):
    return build_panel(source)
