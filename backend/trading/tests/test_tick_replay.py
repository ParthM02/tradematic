import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("zstandard")


def test_recorded_contract_features_wait_for_strike_receipt(source):
    from backend.trading.data.minute import ASSETS
    from backend.trading.features.panel import build_panel

    for asset in ASSETS:
        markets = source.markets[asset]
        markets["known_ms"] = markets.index * 1000 + 30_000
    panel = build_panel(source)
    row = panel.starts[0]
    assert (panel.column("has_contract")[row] == 0).all()
    assert (panel.column("log_moneyness")[row] == 0).all()
    assert (panel.column("has_contract")[row + 1] == 1).all()
    assert (panel.column("opening_basis")[row + 1] > 0).all()


def test_receipt_and_venue_clocks_and_same_side_fills():
    from backend.trading.data.tick_capture import book_rows
    from backend.trading.tick_replay import replay_orders

    book = pd.DataFrame(
        {
            "ts": [950, 1050, 1150],
            "recv": [980, 1200, 1240],
            "yes": [0.3, 0.6, np.nan],
            "no": [0.8, 0.5, 0.2],
        }
    )
    decision = 1000
    assert book_rows(book, [decision], "recv", 2000)[0] == 0
    assert book_rows(book, [1100], "recv", 2000)[0] == 0
    assert book_rows(book, [1100], "ts", 2000)[0] == 1
    assert book_rows(book, [1050], "ts", 2000)[0] == 0
    signals = pd.DataFrame(
        {
            "ticker": ["one"],
            "decision_ms": [decision],
            "side": [0],
            "close_ms": [60_000],
            "decision_ask_ticks": [3000],
            "payout_ticks": [10_000],
        }
    )
    orders = replay_orders(signals, {"one": book}, (100, 250, 4000, 60_000), 2000)
    assert orders.status.tolist() == [
        "filled",
        "no_executable_ask",
        "missing_or_stale_book",
        "expired",
    ]
    assert orders.fill_ask_ticks.iloc[0] == 6000
    assert orders.net_ticks.tolist() == [3800, 0, 0, 0]


def test_repeating_one_contracts_snapshots_does_not_change_tick_fit():
    from backend.trading.train_tick_pricer import fit_residual

    rows = pd.DataFrame(
        {
            "ticker": ["one", "one", "two", "two", "three", "three"],
            "outcome": [1, 1, 0, 0, 1, 1],
            "midpoint": [0.5, 0.55, 0.5, 0.45, 0.6, 0.6],
            "yes_ask": [0.52, 0.57, 0.52, 0.47, 0.62, 0.62],
            "no_ask": [0.52, 0.47, 0.52, 0.57, 0.42, 0.42],
            "impulse": [0.3, 0.5, -0.1, -0.3, 0.4, 0.5],
        }
    )
    repeated = pd.concat([rows, *[rows.loc[rows.ticker.eq("one")]] * 5], ignore_index=True)
    model = fit_residual(rows, ("impulse",))
    expanded = fit_residual(repeated, ("impulse",))
    np.testing.assert_allclose(model["coefficients"], expanded["coefficients"])
