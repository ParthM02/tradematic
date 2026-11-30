from unittest.mock import patch

import pandas as pd
import pytest

from frontend import engine


def test_coin_stop_and_cooldown():
    ticks = pd.DataFrame(
        {
            "product": ["BTC-USD"] * 7,
            "recv": [i * 60000 for i in range(7)],
            "bid": [100, 101, 102, 99, 100, 101, 102],
            "ask": [100, 101, 102, 99, 100, 101, 102],
        }
    )
    params = {
        "asset": "BTC",
        "lookback": 1,
        "capital": 1000,
        "fee": 0,
        "allocation": 100,
        "rule": "momentum",
        "threshold": 0,
        "stop_loss": 1,
        "take_profit": 0,
        "max_hold": 0,
        "cooldown": 2,
    }
    with patch.object(engine, "read_parts", return_value=ticks):
        result = engine.coin(params, 0, 500000)
    # Entry at 102, stopped at 99; two subsequent minutes remain in cash.
    assert result["trades"] == 3
    assert result["points"][5]["equity"] == round(1000 * 99 / 102, 2)


def test_market_duration_validation():
    import django

    django.setup()
    from django.test import Client
    from django.test.utils import override_settings

    with override_settings(ALLOWED_HOSTS=["testserver"]):
        response = Client().get(
            "/api/replay/",
            {
                "start": "2026-11-18",
                "end": "2026-11-19",
                "mode": "prediction",
                "duration": "15m",
                "entry_minute": 15,
            },
        )
    assert response.status_code == 400


def test_combined_portfolio_and_daily_sharpe():
    results = [
        {
            "points": [
                {"time": 86400, "equity": 550},
                {"time": 172800, "equity": 605},
                {"time": 259200, "equity": 610},
            ],
            "wins": 1,
            "completed": 2,
            "trades": 4,
            "detail": "BTC",
        },
        {
            "points": [
                {"time": 86400, "equity": 500},
                {"time": 172800, "equity": 500},
                {"time": 259200, "equity": 500},
            ],
            "wins": 2,
            "completed": 2,
            "trades": 4,
            "detail": "ETH",
        },
    ]
    result = engine.combine(results, 1000, 0, 4 * 86400000)
    assert result["points"][-1]["equity"] == 1110
    assert result["return_pct"] == pytest.approx(11)
    assert result["win_rate"] == 75
    assert result["trades"] == 8
    assert result["sharpe"] is not None


@pytest.mark.parametrize("path", ["/", "/playground/", "/market-viewer/"])
def test_pages_render(path):
    import django

    django.setup()
    from django.test import Client
    from django.test.utils import override_settings

    with override_settings(ALLOWED_HOSTS=["testserver"]):
        assert Client().get(path).status_code == 200
