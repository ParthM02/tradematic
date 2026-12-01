"""Behavioral edge cases for the sampled script replay and evaluator."""

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pandas as pd
import pytest

from frontend.script_replay import run
from frontend.strategy_language import StrategyError, compile_strategy
from frontend.strategy_runtime import evaluate

START = datetime(2026, 1, 1, tzinfo=UTC)
EPOCH = int(START.timestamp() * 1000)
TICKER = "KXBTC15M-EDGE"
HEADER = """strategy "edge"
market prediction
assets BTC
contract_duration 15m
pyramiding false
"""


@pytest.fixture
def capture():
    markets = pd.DataFrame(
        [
            {
                "ticker": TICKER,
                "open_time": START.isoformat(),
                "close_time": (START + timedelta(minutes=15)).isoformat(),
                "recv": EPOCH,
            }
        ]
    )
    settlements = pd.DataFrame([{"ticker": TICKER, "result": "yes"}])
    quotes = pd.DataFrame(
        [
            {
                "symbol": TICKER,
                "recv": EPOCH + i * 60000,
                "yes_bid": 0.2,
                "no_bid": 0.6,
                "yes_bid_sz": 1.0,
                "no_bid_sz": 1.0,
            }
            for i in range(15)
        ]
    )
    spot = pd.DataFrame(
        [
            {"product": "BTC-USD", "recv": EPOCH + i * 60000 + 1000, "bid": 100.0, "ask": 100.0}
            for i in range(-20, 15)
        ]
    )
    data = {"markets": markets, "settlements": settlements, "wb_quote": quotes, "cb_ticker": spot}

    def read(name, columns, filters=None, sources=None):
        return data[name].copy()

    with (
        patch("frontend.script_replay.read_parts", side_effect=read),
        patch("frontend.script_replay.recorded_strikes", return_value={TICKER: (100, EPOCH)}),
        patch("frontend.script_replay.sources_for", return_value=[]),
    ):
        yield data


def replay(source):
    return run(
        compile_strategy(source), START, START + timedelta(days=1), capital=1000, fee_cents=0
    )


def test_limit_at_exact_cent_boundary_fills(capture):
    capture["wb_quote"].loc[:, "no_bid"] = 0.7
    result = replay(HEADER + "when elapsed == 1m:\n    buy yes 1 contracts limit 30c\n")
    assert result["trades"] == 1


def test_invalid_spot_record_is_not_discarded_before_replay(capture):
    bad = pd.DataFrame(
        [{"product": "BTC-USD", "recv": EPOCH + 30000, "bid": float("nan"), "ask": 100.0}]
    )
    capture["cb_ticker"] = pd.concat([capture["cb_ticker"], bad], ignore_index=True)
    result = replay(HEADER + "when elapsed == 1m:\n    buy yes 1 contracts market\n")
    assert result["trades"] == 0


def test_resting_limit_fills_when_spot_is_unavailable(capture):
    capture["cb_ticker"] = capture["cb_ticker"][capture["cb_ticker"].recv < EPOCH + 60000]
    result = replay(HEADER + "when elapsed == 1m:\n    buy yes 1 contracts limit 50c\n")
    assert result["trades"] == 1


def test_simultaneous_orders_cannot_reuse_quote_liquidity(capture):
    source = HEADER.replace("pyramiding false", "pyramiding true") + (
        "when elapsed == 1m:\n    buy yes 1 contracts market\n" * 2
    )
    assert replay(source)["trades"] == 1


def test_later_final_settlement_is_used(capture):
    capture["settlements"] = pd.DataFrame(
        [{"ticker": TICKER, "result": ""}, {"ticker": TICKER, "result": "yes"}]
    )
    assert replay(HEADER + "when elapsed == 1m:\n    buy yes 1 contracts market\n")["trades"] == 1


def test_stale_contract_quote_cannot_fill_market_order(capture):
    capture["wb_quote"] = capture["wb_quote"][capture["wb_quote"].recv <= EPOCH + 60000]
    result = replay(HEADER + "when elapsed == 1m:\n    buy yes 1 contracts market\n")
    assert result["trades"] == 0  # No later book update exists to fill the order.
    later = replay(HEADER + "when elapsed == 2m:\n    buy yes 1 contracts market\n")
    assert later["trades"] == 0


def test_pyramiding_off_blocks_pending_limit_order(capture):
    # Ask is 40c, so a 30c order never crosses and blocks subsequent rules.
    source = HEADER + "when elapsed >= 1m:\n    buy yes 1 contracts limit 30c\n"
    result = replay(source)
    assert result["trades"] == 0
    assert "1 expired limit orders" in result["detail"]


def test_indicators_require_complete_minutes_and_no_future_data():
    source = HEADER + "when rsi(spot.mid, 2m) == 50:\n    buy yes 1 contracts market\n"
    artifact = compile_strategy(source)
    snapshot = {"time": 130, "spot.mid": 100}
    assert evaluate(artifact, snapshot, [(59, {"spot.mid": 100})]) == []
    assert (
        len(evaluate(artifact, snapshot, [(59, {"spot.mid": 100}), (119, {"spot.mid": 100})])) == 1
    )
    with pytest.raises(ValueError, match="future"):
        evaluate(artifact, snapshot, [(131, {"spot.mid": 100})])


@pytest.mark.parametrize("amount", ["0c", "100c"])
def test_limit_price_boundaries_rejected(amount):
    with pytest.raises(StrategyError):
        compile_strategy(HEADER + f"when elapsed == 1m:\n    buy yes 1 contracts limit {amount}\n")


def test_hourly_selection_moves_with_spot():
    tickers = [f"KXBTCD-EDGE-{strike}" for strike in range(97, 104)]
    markets = pd.DataFrame(
        [
            {
                "ticker": t,
                "open_time": START.isoformat(),
                "close_time": (START + timedelta(hours=1)).isoformat(),
                "recv": EPOCH,
            }
            for t in tickers
        ]
    )
    settlements = pd.DataFrame([{"ticker": t, "result": "yes"} for t in tickers])
    quotes = pd.DataFrame(
        [
            {
                "symbol": t,
                "recv": EPOCH + i * 60000,
                "yes_bid": 0.3,
                "no_bid": 0.6,
                "yes_bid_sz": 10.0,
                "no_bid_sz": 10.0,
            }
            for t in tickers
            for i in range(60)
        ]
    )
    spot = pd.DataFrame(
        [
            {
                "product": "BTC-USD",
                "recv": EPOCH + i * 60000 + 1000,
                "bid": float(100 if i <= 0 else 103),
                "ask": float(100 if i <= 0 else 103),
            }
            for i in range(-2, 60)
        ]
    )
    data = {"markets": markets, "settlements": settlements, "wb_quote": quotes, "cb_ticker": spot}

    def read(name, columns, filters=None, sources=None):
        return data[name].copy()

    source = (
        HEADER.replace("15m", "hourly")
        + "when elapsed == 1m or elapsed == 2m:\n    buy yes 1 contracts market\n"
    )
    with (
        patch("frontend.script_replay.read_parts", side_effect=read),
        patch(
            "frontend.script_replay.recorded_strikes",
            return_value={
                ticker: (strike, EPOCH) for ticker, strike in zip(tickers, range(97, 104))
            },
        ),
        patch("frontend.script_replay.sources_for", return_value=[]),
    ):
        result = replay(source)
    # First sample selects 98–102; the next selects 101–103.
    assert result["trades"] == 8


@pytest.mark.parametrize(
    ("indicator", "condition", "prices"),
    [
        ("rsi(spot.mid, 2m)", "== 0", [102, 101, 100]),
        ("rsi(spot.mid, 2m)", "> 66 and rsi(spot.mid, 2m) < 67", [100, 102, 101]),
        ("ema(spot.mid, 3m)", "== strike", [100, 101, 102]),
        ("bb_upper(spot.mid, 3m)", "== spot.mid", [100, 100, 100]),
        ("volatility(spot.mid, 2m)", "== 0%", [100, 100, 100]),
    ],
)
def test_indicator_formula_on_known_values(indicator, condition, prices):
    artifact = compile_strategy(
        HEADER + f"when {indicator} {condition}:\n    buy yes 1 contracts market\n"
    )
    history = [(i * 60 + 59, {"spot.mid": v}) for i, v in enumerate(prices[:-1])]
    snapshot = {"time": (len(prices) - 1) * 60 + 10, "spot.mid": prices[-1], "strike": 101.25}
    assert len(evaluate(artifact, snapshot, history)) == 1


def test_malformed_and_unsupported_artifacts_are_rejected():
    valid = compile_strategy(HEADER + "when elapsed == 1m:\n    buy yes 1 contracts market\n")
    with pytest.raises(TypeError):
        from frontend.strategy_runtime import validate_artifact

        validate_artifact(None)
    changed = {**valid, "schema_version": 999}
    with pytest.raises(ValueError):
        validate_artifact(changed)


def test_replay_no_future_and_no_liquidity(capture):
    capture["wb_quote"].loc[:, "no_bid_sz"] = 0
    result = replay(HEADER + "when elapsed == 1m:\n    buy yes 1 contracts market\n")
    assert result["trades"] == 0


def test_no_future_strike_use(capture):
    with patch(
        "frontend.script_replay.recorded_strikes", return_value={TICKER: (100, EPOCH + 180000)}
    ):
        early = replay(HEADER + "when elapsed == 1m:\n    buy yes 1 contracts market\n")
        known = replay(HEADER + "when elapsed == 3m:\n    buy yes 1 contracts market\n")
    assert early["trades"] == 0
    assert known["trades"] == 1


def test_changed_size_at_same_timestamp_is_not_discarded(capture):
    q = capture["wb_quote"]
    updated = q[q.recv == EPOCH + 120000].copy()
    capture["wb_quote"].loc[capture["wb_quote"].recv == EPOCH + 120000, "no_bid_sz"] = 0.0
    updated.loc[:, "no_bid_sz"] = 1.0
    capture["wb_quote"] = pd.concat([q, updated], ignore_index=True)
    assert (
        replay(HEADER + "when elapsed == 1m:\n    buy yes 1 contracts limit 50c\n")["trades"] == 1
    )


def test_consumed_quote_size_is_not_reused_on_next_sample(capture):
    capture["wb_quote"] = capture["wb_quote"][capture["wb_quote"].recv <= EPOCH + 120000]
    source = HEADER + "when elapsed >= 1m:\n    buy yes 1 contracts market\n"
    assert replay(source)["trades"] == 1


def test_decimal_price_condition_uses_exact_complement(capture):
    capture["wb_quote"].loc[:, "no_bid"] = 0.7
    result = replay(
        HEADER + "when elapsed == 1m and yes.ask <= 30c:\n    buy yes 1 contracts limit 30c\n"
    )
    assert result["trades"] == 1


def test_conflicting_final_settlements_are_rejected(capture):
    capture["settlements"] = pd.DataFrame(
        [{"ticker": TICKER, "result": "yes"}, {"ticker": TICKER, "result": "no"}]
    )
    with pytest.raises(ValueError, match="Conflicting final settlement"):
        replay(HEADER + "when elapsed == 1m:\n    buy yes 1 contracts market\n")


def test_contract_without_quote_book_is_reported(capture):
    capture["wb_quote"] = capture["wb_quote"].iloc[0:0]
    result = replay(HEADER + "when elapsed == 1m:\n    buy yes 1 contracts market\n")
    assert result["trades"] == 0
    assert "1 markets without quote books" in result["detail"]


def test_contract_history_accumulates_outside_hourly_selection():
    tickers = [f"KXBTCD-HISTORY-{strike}" for strike in range(97, 104)]
    markets = pd.DataFrame(
        [
            {
                "ticker": t,
                "open_time": START.isoformat(),
                "close_time": (START + timedelta(hours=1)).isoformat(),
                "recv": EPOCH,
            }
            for t in tickers
        ]
    )
    settlements = pd.DataFrame([{"ticker": t, "result": "yes"} for t in tickers])
    quotes = pd.DataFrame(
        [
            {
                "symbol": t,
                "recv": EPOCH + i * 60000,
                "yes_bid": 0.3,
                "no_bid": 0.6,
                "yes_bid_sz": 10.0,
                "no_bid_sz": 10.0,
            }
            for t in tickers
            for i in range(60)
        ]
    )
    # Three successive evaluations select 97–99, then 101–103, then 98–102.
    values = {0: 97.0, 1: 103.0, 2: 100.0}
    spot = pd.DataFrame(
        [
            {
                "product": "BTC-USD",
                "recv": EPOCH + i * 60000 + 1000,
                "bid": values.get(i, 100.0),
                "ask": values.get(i, 100.0),
            }
            for i in range(-2, 60)
        ]
    )
    data = {"markets": markets, "settlements": settlements, "wb_quote": quotes, "cb_ticker": spot}

    def read(name, columns, filters=None, sources=None):
        return data[name].copy()

    source = (
        HEADER.replace("15m", "hourly")
        + "when elapsed == 3m and ema(yes.ask, 2m) == 40c:\n    buy yes 1 contracts market\n"
    )
    with (
        patch("frontend.script_replay.read_parts", side_effect=read),
        patch(
            "frontend.script_replay.recorded_strikes",
            return_value={t: (strike, EPOCH) for t, strike in zip(tickers, range(97, 104))},
        ),
        patch("frontend.script_replay.sources_for", return_value=[]),
    ):
        result = replay(source)
    assert result["trades"] == 5


def test_reused_quote_does_not_create_indicator_sample(capture):
    capture["wb_quote"] = capture["wb_quote"][capture["wb_quote"].recv != EPOCH + 120000]
    source = (
        HEADER + "when elapsed == 2m and ema(yes.ask, 2m) == 40c:\n    buy yes 1 contracts market\n"
    )
    assert replay(source)["trades"] == 0


def test_reused_spot_does_not_create_indicator_sample(capture):
    capture["cb_ticker"] = capture["cb_ticker"][capture["cb_ticker"].recv != EPOCH + 61000]
    source = (
        HEADER
        + "when elapsed == 2m and ema(spot.mid, 2m) == strike:\n    buy yes 1 contracts market\n"
    )
    assert replay(source)["trades"] == 0


def test_settlement_sharpe_includes_flat_days():
    import math
    from statistics import mean, stdev

    from frontend.script_replay import settlement_sharpe_stats

    start = EPOCH
    points = [
        {"time": EPOCH // 1000, "equity": 1000},
        {"time": EPOCH // 1000 + 3600, "equity": 1100},
        {"time": EPOCH // 1000 + 2 * 86400 + 3600, "equity": 1210},
    ]
    daily = [0.1, 0.0, 0.1]
    stats = settlement_sharpe_stats(points, 1000, start, start + 3 * 86400000)
    assert stats["sharpe_reason"] is None
    assert stats["sharpe"] == pytest.approx(mean(daily) / stdev(daily) * math.sqrt(365))
    assert settlement_sharpe_stats(points[:1], 1000, start, start + 3 * 86400000) == {
        "sharpe": None,
        "sharpe_reason": "Daily returns have zero volatility",
    }
    assert settlement_sharpe_stats(points, 1000, start, start + 86400000) == {
        "sharpe": None,
        "sharpe_reason": "Needs at least 2 daily returns",
    }


def test_sharpe_assigns_midnight_events_to_the_new_utc_day():
    import math
    from statistics import mean, stdev

    from frontend.script_replay import settlement_sharpe_stats

    points = [
        {"time": EPOCH / 1000, "equity": 1000},
        {"time": EPOCH / 1000 + 86400, "equity": 1100},
    ]
    daily = [0.0, 0.1]
    stats = settlement_sharpe_stats(points, 1000, EPOCH, EPOCH + 2 * 86400000)
    assert stats["sharpe"] == pytest.approx(mean(daily) / stdev(daily) * math.sqrt(365))


def test_recorded_strike_known_time_and_conflicts():
    from frontend.market_viewer import recorded_strikes

    rows = [
        {
            "type": "market",
            "recv_ns": (EPOCH + 3000) * 1000000,
            "data": {"ticker": "X", "floor_strike": None},
        },
        {
            "type": "market",
            "recv_ns": (EPOCH + 5000) * 1000000,
            "data": {"ticker": "X", "floor_strike": "100.25"},
        },
        {
            "type": "market",
            "recv_ns": (EPOCH + 9000) * 1000000,
            "data": {"ticker": "X", "floor_strike": "100.25"},
        },
        {
            "type": "market",
            "recv_ns": (EPOCH + 6000) * 1000000,
            "data": {"ticker": "Y", "floor_strike": "50"},
        },
        {
            "type": "market",
            "recv_ns": (EPOCH + 7000) * 1000000,
            "data": {"ticker": "Y", "floor_strike": "51"},
        },
    ]
    with (
        patch("frontend.market_viewer.hour_files", return_value=["dummy"]),
        patch("frontend.market_viewer.iter_records", return_value=rows),
    ):
        assert recorded_strikes(["X", "Y"], with_times=True) == {"X": (100.25, EPOCH + 5000)}
        assert recorded_strikes(["X", "Y"]) == {"X": 100.25}


def test_book_signal_and_fill_between_minute_boundaries(capture):
    q = capture["wb_quote"]
    updates = pd.DataFrame(
        [
            {
                "symbol": TICKER,
                "recv": EPOCH + 70100,
                "yes_bid": 0.2,
                "no_bid": 0.7,
                "yes_bid_sz": 1.0,
                "no_bid_sz": 1.0,
            },
            {
                "symbol": TICKER,
                "recv": EPOCH + 71200,
                "yes_bid": 0.2,
                "no_bid": 0.7,
                "yes_bid_sz": 1.0,
                "no_bid_sz": 1.0,
            },
        ]
    )
    capture["wb_quote"] = pd.concat([q, updates], ignore_index=True)
    source = (
        HEADER
        + "when elapsed >= 70s and elapsed < 71s and yes.ask <= 30c:\n    buy yes 1 contracts limit 30c\n"
    )
    assert replay(source)["trades"] == 1


def test_coinbase_tick_triggers_between_minute_boundaries(capture):
    capture["cb_ticker"] = pd.concat(
        [
            capture["cb_ticker"],
            pd.DataFrame(
                [{"product": "BTC-USD", "recv": EPOCH + 70100, "bid": 101.0, "ask": 101.0}]
            ),
        ],
        ignore_index=True,
    )
    capture["wb_quote"] = pd.concat(
        [
            capture["wb_quote"],
            pd.DataFrame(
                [
                    {
                        "symbol": TICKER,
                        "recv": EPOCH + 71200,
                        "yes_bid": 0.2,
                        "no_bid": 0.6,
                        "yes_bid_sz": 1.0,
                        "no_bid_sz": 1.0,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    source = (
        HEADER
        + "when elapsed >= 70s and elapsed < 71s and spot.mid > strike:\n    buy yes 1 contracts market\n"
    )
    assert replay(source)["trades"] == 1
