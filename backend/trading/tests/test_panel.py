import copy

import numpy as np
import pandas as pd

from backend.trading.data.minute import ASSETS, _spot
from backend.trading.features.panel import build_panel


def test_coinbase_open_timestamp_is_available_only_at_bar_end(tmp_path):
    path = tmp_path / "coinbase"
    path.mkdir()
    pd.DataFrame(
        {
            "dt": ["2026-01-09T00:00:00Z"],
            "open": [99.0],
            "high": [102.0],
            "low": [98.0],
            "close": [101.0],
            "volume": [5.0],
        }
    ).to_csv(path / "btcusd_m1_bars_coinbase.csv", index=False)
    rows = _spot(tmp_path, "BTC")
    assert rows.index[0] == int(pd.Timestamp("2026-01-09T00:01:00Z").timestamp())
    assert rows.close.iloc[0] == 101


def test_future_market_and_spot_bars_cannot_change_current_features(source, panel):
    changed = copy.deepcopy(source)
    timestamp = source.starts[0] + 10 * 60
    for asset in ASSETS:
        spot, candles, markets = changed.spot[asset], changed.candles[asset], changed.markets[asset]
        spot.loc[spot.index > timestamp, ["open", "high", "low", "close"]] *= 5
        candles.loc[candles.index > timestamp, ["yes_bid", "yes_ask"]] = 0.9
        markets.loc[:, "outcome"] = 1 - markets.outcome
    revised = build_panel(changed)
    index = int(np.searchsorted(panel.timestamps, timestamp))
    np.testing.assert_array_equal(panel.inputs(index), revised.inputs(index))
    np.testing.assert_array_equal(panel.quotes[index], revised.quotes[index])
    assert (panel.labels(index) != revised.labels(index)).all()


def test_expiration_and_post_expiration_quotes_are_excluded(tmp_path):
    from backend.trading.data.minute import _candles

    path = tmp_path / "kalshi"
    path.mkdir()
    start = 1_800_000_000
    markets = pd.DataFrame({"ticker": ["KXBTC15M-test"]}, index=pd.Index([start], name="opened"))
    pd.DataFrame(
        {
            "ticker": ["KXBTC15M-test"] * 3,
            "end_ts": [start + 14 * 60, start + 15 * 60, start + 16 * 60],
            "elapsed_minute": [14, 15, 16],
            "yes_bid": [0.2, 1.0, 1.0],
            "yes_ask": [0.3, 1.0, 1.0],
            "no_ask": [0.8, 0.0, 0.0],
            "last_price": [0.25, 1.0, 1.0],
            "volume": [100, 100, 100],
        }
    ).to_csv(path / "candles_BTCUSD.csv", index=False)
    candles, excluded = _candles(tmp_path, "BTC", markets)
    assert list(candles.index) == [start + 14 * 60]
    assert candles.no_bid.iloc[0] == 0.7
    assert excluded == 2
