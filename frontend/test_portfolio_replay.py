from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from frontend.portfolio_replay import simulate
from frontend.strategy_language import StrategyError, compile_strategy

BASE = """strategy "portfolio"
market prediction
assets BTC
contract_duration 15m
pyramiding false
"""


def simulated(
    extra="",
    rule="when elapsed == 1s:\n    buy yes 1 contracts market\n",
    capital=100,
    spot_values=None,
):
    artifact = compile_strategy(BASE + extra + rule)
    row = SimpleNamespace(
        ticker="KXBTC15M-T",
        open_ms=0,
        close_ms=900000,
        recv=0,
        strike_known_ms=0,
        strike=100.0,
        result="yes",
    )
    book = pd.DataFrame(
        {
            "recv": [1000, 2000, 3000, 4000],
            "yes_bid": [0.6, 0.6, 0.2, 0.2],
            "no_bid": [0.3, 0.3, 0.3, 0.3],
            "yes_bid_sz": [10.0] * 4,
            "no_bid_sz": [10.0] * 4,
        }
    )
    times = np.array([0, 1000, 2000, 3000, 4000], dtype="int64")
    values = np.array(spot_values if spot_values is not None else [100.0] * 5)
    return simulate(
        artifact,
        [(row, book)],
        {"BTC": (times, values, values)},
        0,
        900000,
        capital,
        0,
        book_age_ms=60000,
        spot_age_ms=60000,
    )


def test_cash_mark_to_market_and_settlement():
    result = simulated()
    assert result["trades"] == 1
    assert result["return_pct"] == pytest.approx(0.3)
    assert result["drawdown"] == pytest.approx(0.5)
    assert result["win_rate"] == 100


def test_invalid_spot_update_blocks_signals_until_a_valid_quote_returns():
    rule = "when elapsed == 2s:\n    buy yes 1 contracts market\n"
    assert simulated(rule=rule)["trades"] == 1
    assert (
        simulated(rule=rule, spot_values=[100, float("nan"), float("nan"), 100, 100])["trades"] == 0
    )


def test_unchanged_book_does_not_restore_consumed_liquidity():
    artifact = compile_strategy(BASE + "when elapsed >= 1s:\n    buy yes 1 contracts market\n")
    row = SimpleNamespace(
        ticker="KXBTC15M-T",
        open_ms=0,
        close_ms=900000,
        recv=0,
        strike_known_ms=0,
        strike=100.0,
        result="yes",
    )
    book = pd.DataFrame(
        {
            "recv": [1000, 2000, 3000, 4000],
            "yes_bid": [0.2] * 4,
            "no_bid": [0.5] * 4,
            "yes_bid_sz": [1.0] * 4,
            "no_bid_sz": [1.0] * 4,
        }
    )
    times = np.array([0, 1000, 2000, 3000, 4000], dtype="int64")
    values = np.array([100.0] * 5)

    def replay():
        return simulate(
            artifact,
            [(row, book)],
            {"BTC": (times, values, values)},
            0,
            900000,
            100,
            0,
            book_age_ms=60000,
            spot_age_ms=60000,
        )

    assert replay()["trades"] == 1
    book.loc[3, "no_bid"] = 0.6
    assert replay()["trades"] == 2


def test_out_of_range_bid_cannot_create_negative_ask_or_fill():
    artifact = compile_strategy(BASE + "when elapsed >= 1s:\n    buy no 1 contracts market\n")
    row = SimpleNamespace(
        ticker="KXBTC15M-T",
        open_ms=0,
        close_ms=900000,
        recv=0,
        strike_known_ms=0,
        strike=100.0,
        result="yes",
    )
    book = pd.DataFrame(
        {
            "recv": [1000, 2000],
            "yes_bid": [1.0000000000005] * 2,
            "no_bid": [0.0] * 2,
            "yes_bid_sz": [1.0] * 2,
            "no_bid_sz": [1.0] * 2,
        }
    )
    times = np.array([0, 1000, 2000], dtype="int64")
    values = np.array([100.0] * 3)
    result = simulate(
        artifact,
        [(row, book)],
        {"BTC": (times, values, values)},
        0,
        900000,
        100,
        0,
        book_age_ms=60000,
        spot_age_ms=60000,
    )
    assert result["trades"] == 0
    assert result["return_pct"] == 0


def test_position_and_order_state_tracks_fills_and_limits_reentry():
    rule = """when position.yes_qty == 0 and orders.submitted == 0 and portfolio.cash >= 1usd:
    buy yes 1 contracts market
when position.yes_qty == 1 and position.no_qty == 0 and position.yes_avg <= 71c and position.yes_pnl < 0usd and orders.open == 0:
    buy no 1 contracts market
"""
    result = simulated(rule=rule)
    assert result["trades"] == 2


def test_cash_and_exposure_reject_orders():
    assert simulated(capital=0.5)["trades"] == 0
    assert simulated(extra="max_exposure 0.5usd\n")["trades"] == 0


def test_daily_loss_halts_new_orders_and_order_count_caps_pyramiding():
    rule = "when elapsed == 1s or elapsed >= 3s:\n    buy yes 1 contracts market\n"
    assert simulated(extra="max_daily_loss 0.2usd\n", rule=rule)["trades"] == 1
    repeated = "when elapsed >= 1s:\n    buy yes 1 contracts market\n"
    assert simulated(extra="max_orders_per_contract 1\n", rule=repeated)["trades"] == 1


@pytest.mark.parametrize(
    "declaration", ["max_exposure -1usd", "max_daily_loss 0usd", "max_orders_per_contract 0"]
)
def test_invalid_risk_limit_rejected(declaration):
    with pytest.raises(StrategyError):
        compile_strategy(
            BASE + declaration + "\nwhen elapsed == 1s:\n    buy yes 1 contracts market\n"
        )


def test_resting_order_does_not_fill_at_equal_ask_without_queue_evidence():
    artifact = compile_strategy(BASE + "when elapsed == 1s:\n    buy yes 1 contracts limit 40c\n")
    row = SimpleNamespace(
        ticker="KXBTC15M-T",
        open_ms=0,
        close_ms=900000,
        recv=0,
        strike_known_ms=0,
        strike=100.0,
        result="yes",
    )
    # An order rests at 40c when ask is 50c; it must not fill merely when ask reaches 40c.
    book = pd.DataFrame(
        {
            "recv": [1000, 2000],
            "yes_bid": [0.2, 0.2],
            "no_bid": [0.5, 0.6],
            "yes_bid_sz": [10.0, 10.0],
            "no_bid_sz": [10.0, 10.0],
        }
    )
    times = np.array([0, 1000, 2000], dtype="int64")
    values = np.array([100.0] * 3)
    result = simulate(
        artifact,
        [(row, book)],
        {"BTC": (times, values, values)},
        0,
        900000,
        100,
        0,
        book_age_ms=60000,
        spot_age_ms=60000,
    )
    assert result["trades"] == 0
    book.loc[len(book)] = [3000, 0.2, 0.61, 10.0, 10.0]
    result = simulate(
        artifact,
        [(row, book)],
        {"BTC": (times, values, values)},
        0,
        900000,
        100,
        0,
        book_age_ms=60000,
        spot_age_ms=60000,
    )
    assert result["trades"] == 1


def test_cash_is_shared_between_simultaneous_contracts():
    artifact = compile_strategy(BASE + "when elapsed == 1s:\n    buy yes 1 contracts limit 70c\n")
    rows = [
        SimpleNamespace(
            ticker=f"KXBTC15M-{i}",
            open_ms=0,
            close_ms=900000,
            recv=0,
            strike_known_ms=0,
            strike=100.0,
            result="yes",
        )
        for i in range(2)
    ]
    book = pd.DataFrame(
        {
            "recv": [1000, 2000],
            "yes_bid": [0.2, 0.2],
            "no_bid": [0.3, 0.3],
            "yes_bid_sz": [10.0, 10.0],
            "no_bid_sz": [10.0, 10.0],
        }
    )
    times = np.array([0, 1000, 2000], dtype="int64")
    values = np.array([100.0] * 3)
    result = simulate(
        artifact,
        [(row, book) for row in rows],
        {"BTC": (times, values, values)},
        0,
        900000,
        1,
        0,
        book_age_ms=60000,
        spot_age_ms=60000,
    )
    assert result["trades"] == 1
    assert "rejected by cash or risk limits" in result["detail"]


def test_settlement_delay_locks_cash_and_excludes_unsettled_win_rate():
    artifact = compile_strategy(BASE + "when elapsed == 1s:\n    buy yes 1 contracts market\n")
    rows = [
        SimpleNamespace(
            ticker=f"KXBTC15M-{i}",
            open_ms=i * 900000,
            close_ms=(i + 1) * 900000,
            recv=i * 900000,
            strike_known_ms=i * 900000,
            strike=100.0,
            result="yes",
        )
        for i in range(2)
    ]

    def book(open_ms):
        return pd.DataFrame(
            {
                "recv": [open_ms + 1000, open_ms + 2000],
                "yes_bid": [0.6, 0.6],
                "no_bid": [0.3, 0.3],
                "yes_bid_sz": [10.0, 10.0],
                "no_bid_sz": [10.0, 10.0],
            }
        )

    times = np.array([0, 1000, 2000, 900000, 901000, 902000], dtype="int64")
    values = np.full(len(times), 100.0)
    spot = {"BTC": (times, values, values)}
    markets = [(row, book(row.open_ms)) for row in rows]
    instant = simulate(
        artifact, markets, spot, 0, 1800000, 1, 0, book_age_ms=60000, spot_age_ms=60000
    )
    delayed = simulate(
        artifact,
        markets,
        spot,
        0,
        1800000,
        1,
        0,
        book_age_ms=60000,
        spot_age_ms=60000,
        settlement_delay_ms=15000,
    )
    assert instant["trades"] == 2
    assert delayed["trades"] == 1
    unfinished = simulate(
        artifact,
        markets[:1],
        spot,
        0,
        900000,
        1,
        0,
        book_age_ms=60000,
        spot_age_ms=60000,
        settlement_delay_ms=15000,
    )
    assert unfinished["points"][-1]["equity"] == pytest.approx(0.9)
    assert unfinished["win_rate"] is None
    assert "1 awaiting settlement" in unfinished["detail"]
    settled = simulate(
        artifact,
        markets[:1],
        spot,
        0,
        915000,
        1,
        0,
        book_age_ms=60000,
        spot_age_ms=60000,
        settlement_delay_ms=15000,
    )
    assert settled["points"][-1]["equity"] == pytest.approx(1.3)
    assert settled["points"][-1]["time"] == 915
    assert settled["win_rate"] == 100


def test_daily_loss_latches_between_simultaneous_settlements():
    artifact = compile_strategy(
        BASE + "max_daily_loss 0.4usd\nwhen elapsed == 1s:\n    buy yes 1 contracts market\n"
    )
    rows = [
        SimpleNamespace(
            ticker=f"KXBTC15M-{i}",
            open_ms=start,
            close_ms=start + 900000,
            recv=start,
            strike_known_ms=start,
            strike=100.0,
            result=outcome,
        )
        for i, (start, outcome) in enumerate([(0, "no"), (0, "yes"), (900000, "yes")])
    ]

    def book(start):
        return pd.DataFrame(
            {
                "recv": [start + 1000, start + 2000],
                "yes_bid": [0.5, 0.5],
                "no_bid": [0.5, 0.5],
                "yes_bid_sz": [10.0, 10.0],
                "no_bid_sz": [10.0, 10.0],
            }
        )

    times = np.array([0, 1000, 2000, 900000, 901000, 902000], dtype="int64")
    values = np.full(len(times), 100.0)
    result = simulate(
        artifact,
        [(row, book(row.open_ms)) for row in rows],
        {"BTC": (times, values, values)},
        0,
        1800000,
        10,
        0,
        book_age_ms=60000,
        spot_age_ms=60000,
    )
    assert result["trades"] == 2
    assert "rejected by cash or risk limits" in result["detail"]


def test_midnight_settlement_applies_loss_to_new_day_and_resets_next_day():
    artifact = compile_strategy(
        BASE + "max_daily_loss 0.4usd\nwhen elapsed == 1s:\n    buy yes 1 contracts market\n"
    )
    starts = [86400000 - 915000, 86400000, 172800000]
    rows = [
        SimpleNamespace(
            ticker=f"KXBTC15M-{i}",
            open_ms=start,
            close_ms=start + 900000,
            recv=start,
            strike_known_ms=start,
            strike=100.0,
            result="no" if i == 0 else "yes",
        )
        for i, start in enumerate(starts)
    ]

    def book(start):
        return pd.DataFrame(
            {
                "recv": [start + 1000, start + 2000],
                "yes_bid": [0.5, 0.5],
                "no_bid": [0.5, 0.5],
                "yes_bid_sz": [10.0, 10.0],
                "no_bid_sz": [10.0, 10.0],
            }
        )

    times = np.array(
        [start + offset for start in starts for offset in (0, 1000, 2000)], dtype="int64"
    )
    values = np.full(len(times), 100.0)
    result = simulate(
        artifact,
        [(row, book(row.open_ms)) for row in rows],
        {"BTC": (times, values, values)},
        starts[0],
        starts[2] + 900000,
        10,
        0,
        book_age_ms=60000,
        spot_age_ms=60000,
        settlement_delay_ms=15000,
    )
    assert result["trades"] == 2
    assert "2 orders rejected by cash or risk limits" in result["detail"]


def test_expiry_and_other_contract_settlement_release_funds_before_new_orders():
    source = (
        BASE
        + """when elapsed == 1s and yes.ask <= 50c:
    buy yes 1 contracts market
when elapsed == 1s and yes.ask > 50c:
    buy yes 1 contracts limit 40c
"""
    )
    artifact = compile_strategy(source)
    rows = [
        SimpleNamespace(
            ticker=f"KXBTC15M-{i}",
            open_ms=i * 900000,
            close_ms=(i + 1) * 900000,
            recv=i * 900000,
            strike_known_ms=i * 900000,
            strike=100.0,
            result="yes",
        )
        for i in range(3)
    ]

    def book(i):
        return pd.DataFrame(
            {
                "recv": [i * 900000 + 1000, i * 900000 + 2000],
                "yes_bid": [0.2, 0.2] if i == 1 else [0.5, 0.5],
                "no_bid": [0.3, 0.3] if i == 1 else [0.5, 0.5],
                "yes_bid_sz": [10.0, 10.0],
                "no_bid_sz": [10.0, 10.0],
            }
        )

    times = np.array(
        [i * 900000 + offset for i in range(3) for offset in (0, 1000, 2000)], dtype="int64"
    )
    values = np.full(len(times), 100.0)
    result = simulate(
        artifact,
        [(row, book(i)) for i, row in enumerate(rows)],
        {"BTC": (times, values, values)},
        0,
        2700000,
        1.4,
        0,
        book_age_ms=60000,
        spot_age_ms=60000,
        settlement_delay_ms=900000,
    )
    assert result["trades"] == 2
    assert "1 expired limit orders" in result["detail"]
    assert "1 awaiting settlement" in result["detail"]


def test_easy_builder_and_script_use_identical_compiled_strategy():
    import django

    django.setup()
    from unittest.mock import patch

    from django.test import Client
    from django.test.utils import override_settings

    params = {
        "asset": "BTC",
        "mode": "prediction",
        "duration": "15m",
        "side": "yes",
        "entry_basis": "after_open",
        "entry_minute": "5",
        "min_price": "20",
        "max_price": "80",
        "contracts": "1",
        "max_spread": "10",
        "start": "2026-11-18",
        "end": "2026-11-18",
        "capital": "1000",
        "max_exposure": "100",
        "max_daily_loss": "10",
        "max_orders_per_contract": "3",
        "fee_model": "fixed",
        "contract_fee": "1",
        "latency": "0",
        "settlement_delay": "15",
        "max_age": "2",
        "spot_max_age": "10",
    }
    with override_settings(ALLOWED_HOSTS=["testserver"]):
        client = Client()
        builder = client.get("/api/strategy/builder/", params)
        assert builder.status_code == 200
        source = builder.json()["source"]
        assert compile_strategy(source)["strategy"]["risk"] == {
            "max_exposure": 100.0,
            "max_daily_loss": 10.0,
            "max_orders_per_contract": 3,
        }
        with patch("frontend.views.script_replay.run", return_value={"detail": "ok"}) as runner:
            assert client.get("/api/replay/", params).status_code == 200
            easy_args, easy_kwargs = runner.call_args
            response = client.post(
                "/api/strategy/replay/",
                data=__import__("json").dumps(
                    {
                        "source": source,
                        "start": params["start"],
                        "end": params["end"],
                        "capital": 1000,
                        "fee": 1,
                        "fee_model": "fixed",
                        "book_age": 2,
                        "spot_age": 10,
                        "latency": 0,
                        "settlement_delay": 15,
                    }
                ),
                content_type="application/json",
            )
            assert response.status_code == 200
            script_args, script_kwargs = runner.call_args
            assert easy_args == script_args
            assert easy_kwargs == script_kwargs
            assert easy_kwargs["settlement_delay_ms"] == 15000
            assert (
                client.get("/api/replay/", {**params, "settlement_delay": "-1"}).status_code == 400
            )
            response = client.post(
                "/api/strategy/replay/",
                data=__import__("json").dumps(
                    {
                        "source": source,
                        "start": params["start"],
                        "end": params["end"],
                        "settlement_delay": 1.5,
                    }
                ),
                content_type="application/json",
            )
            assert response.status_code == 400
            for delay, expected in [(0, 200), (604800, 200), (604801, 400), (-1, 400), (1.5, 400)]:
                easy = client.get("/api/replay/", {**params, "settlement_delay": str(delay)})
                script = client.post(
                    "/api/strategy/replay/",
                    data=__import__("json").dumps(
                        {
                            "source": source,
                            "start": params["start"],
                            "end": params["end"],
                            "settlement_delay": delay,
                        }
                    ),
                    content_type="application/json",
                )
                assert easy.status_code == script.status_code == expected
