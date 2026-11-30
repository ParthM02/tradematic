"""Compare indexed tick indicators against the existing reference evaluator."""

import pytest

from frontend.strategy_language import compile_strategy
from frontend.strategy_runtime import evaluate, evaluate_validated
from frontend.tick_history import TickHistory, TickSeries


@pytest.mark.parametrize(
    "condition",
    [
        "percent_change(spot.mid, 2m) > 1%",
        "sma(spot.mid, 2m) < spot.mid",
        "ema(spot.mid, 3m) < spot.mid",
        "rsi(spot.mid, 2m) > 50",
        "bb_upper(spot.mid, 3m) > spot.mid",
        "bb_lower(spot.mid, 3m) < spot.mid",
        "volatility(spot.mid, 2m) > 0%",
    ],
)
def test_indexed_history_matches_reference(condition):
    source = f"""strategy "indicator parity"
market prediction
assets BTC
contract_duration 15m
pyramiding false
when {condition}:
    buy yes 1 contracts market
"""
    artifact = compile_strategy(source)
    records = [(10, {"spot.mid": 100.0}), (70, {"spot.mid": 101.0}), (130, {"spot.mid": 103.0})]
    snap = {"time": 130.0, "spot.mid": 103.0}
    reference = evaluate(artifact, snap, records)
    series = TickSeries([10000, 70000, 130000, 179000], {"spot.mid": [100.0, 101.0, 103.0, 999.0]})
    history = TickHistory(series, TickSeries([], {}))
    history.spot_index = 2
    assert evaluate_validated(artifact, snap, history) == reference
