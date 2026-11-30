import copy
import json

import pytest

from frontend.strategy_language import StrategyError, compile_strategy
from frontend.strategy_runtime import evaluate, evaluate_validated, validate_artifact

SOURCE = """strategy "Spot momentum"
market prediction
assets BTC, ETH
contract_duration 15m
pyramiding false

let momentum = percent_change(spot.mid, 5m)
when elapsed >= 5m and momentum > 0.05% and yes.ask <= 60c:
    buy yes 1 contracts limit 60c
"""


def test_compilation_is_deterministic_and_artifact_is_verified():
    artifact = compile_strategy(SOURCE)
    assert artifact == compile_strategy(SOURCE)
    assert artifact["strategy"]["rules"][0]["action"]["limit_price"] == 0.6
    assert validate_artifact(json.loads(json.dumps(artifact))) == artifact
    changed = copy.deepcopy(artifact)
    changed["strategy"]["rules"][0]["action"]["quantity"] = 99
    with pytest.raises(ValueError, match="does not match"):
        validate_artifact(changed)


def test_tick_evaluation_is_causal_and_obeys_outstanding_order():
    artifact = compile_strategy(SOURCE)
    snapshot = {"time": 300, "elapsed": 300, "spot.mid": 100.1, "yes.ask": 0.55}
    history = [(0, {"spot.mid": 100.0}), (200, {"spot.mid": 100.05})]
    assert evaluate(artifact, snapshot, history) == [
        {"side": "yes", "quantity": 1, "order_type": "limit", "limit_price": 0.6}
    ]
    assert evaluate(artifact, snapshot, history, outstanding=True) == []
    assert evaluate(artifact, snapshot, []) == []
    assert evaluate(artifact, {**snapshot, "yes.ask": None}, history) == []
    with pytest.raises(ValueError, match="future"):
        evaluate(artifact, snapshot, [(301, {"spot.mid": 99})])


def test_pyramiding_and_market_orders():
    src = SOURCE.replace("pyramiding false", "pyramiding true").replace("limit 60c", "market")
    assert (
        evaluate(
            compile_strategy(src),
            {"time": 300, "elapsed": 300, "spot.mid": 101, "yes.ask": 0.5},
            [(0, {"spot.mid": 100})],
            outstanding=True,
        )[0]["order_type"]
        == "market"
    )


def test_functions_multiline_conditions_and_safe_arithmetic():
    source = """strategy "functions"
market prediction
assets BTC
contract_duration 15m
pyramiding false
fn midpoint(a, b) = (a + b) / 2
let middle = midpoint(yes.bid, yes.ask)
when middle > 40c
    and position.yes_qty == 0
    and portfolio.cash >= 1usd:
    buy yes 1 contracts market
"""
    artifact = compile_strategy(source)
    snap = {"time": 1, "yes.bid": 0.4, "yes.ask": 0.6, "position.yes_qty": 0, "portfolio.cash": 5}
    assert len(evaluate(artifact, snap, [])) == 1
    assert evaluate(artifact, {**snap, "position.yes_qty": 1}, []) == []
    assert evaluate(artifact, {**snap, "portfolio.cash": None}, []) == []
    zero = source.replace("(a + b) / 2", "(a + b) / 0")
    assert evaluate(compile_strategy(zero), snap, []) == []


def test_bounded_rule_loop_expands_without_runtime_code():
    source = """strategy "loop"
market prediction
assets BTC
contract_duration 15m
pyramiding true
for minute in 1..3:
    when elapsed == {minute}m:
        buy yes {minute} contracts market
"""
    artifact = compile_strategy(source)
    assert len(artifact["strategy"]["rules"]) == 3
    assert evaluate(artifact, {"time": 120, "elapsed": 120}, [])[0]["quantity"] == 2
    with pytest.raises(StrategyError, match="at most 16"):
        compile_strategy(source.replace("1..3", "1..17"))


def test_indicator_expansion_and_large_numbers_are_bounded():
    base = SOURCE.split("let momentum")[0]
    chain = "let v0 = spot.mid\n" + "".join(
        f"let v{i} = v{i - 1} + v{i - 1}\n" for i in range(1, 22)
    )
    with pytest.raises(StrategyError, match="too complex"):
        compile_strategy(
            base + chain + "when sma(v21, 2m) > spot.mid:\n    buy yes 1 contracts market\n"
        )
    for value in ("9" * 400, "9" * 400 + "c"):
        with pytest.raises(StrategyError, match="supported range"):
            compile_strategy(base + f"when {value} > 0:\n    buy yes 1 contracts market\n")
    with pytest.raises(StrategyError, match="function"):
        compile_strategy(
            base + "fn __unit__(x, y) = x\nwhen elapsed > 1s:\n    buy yes 1 contracts market\n"
        )
    with pytest.raises(StrategyError, match="in function"):
        compile_strategy(
            base
            + 'fn broken(x) = __import__("os")\nwhen elapsed > 1s:\n    buy yes 1 contracts market\n'
        )


def test_derived_indicator_with_variable_and_future_data():
    from frontend.tick_history import TickHistory, TickSeries

    source = """strategy "derived"
market prediction
assets BTC
contract_duration 15m
pyramiding false
let midpoint = (spot.bid + spot.ask) / 2
when sma(midpoint, 2m) < spot.mid:
    buy yes 1 contracts market
"""
    artifact = compile_strategy(source)
    records = [
        (0, {"spot.bid": 99.0, "spot.ask": 101.0}),
        (60, {"spot.bid": 101.0, "spot.ask": 103.0}),
    ]
    snap = {"time": 120, "spot.bid": 103.0, "spot.ask": 105.0, "spot.mid": 104.0}
    series = TickSeries(
        [0, 60000, 120000, 121000],
        {"spot.bid": [99, 101, 103, 999], "spot.ask": [101, 103, 105, 1001]},
    )
    history = TickHistory(series, TickSeries([], {}))
    history.spot_index = 2
    assert evaluate(artifact, snap, records) == evaluate_validated(artifact, snap, history)
    assert len(evaluate(artifact, snap, records)) == 1


@pytest.mark.parametrize(
    "bad",
    [
        SOURCE.replace("yes.ask <= 60c", "yes.ask <= 5m"),
        SOURCE.replace("spot.mid, 5m", "spot.mid, 0m"),
        SOURCE.replace("yes.ask <= 60c", '__import__("os").system("whoami")'),
        SOURCE.replace("yes.ask <= 60c", "yes.bid.__class__ == 0"),
        SOURCE.replace("limit 60c", "limit 100c"),
        SOURCE.replace("assets BTC, ETH", "assets BTC, BTC"),
        SOURCE.replace("pyramiding false", "pyramiding maybe"),
    ],
)
def test_invalid_programs_are_rejected(bad):
    with pytest.raises(StrategyError):
        compile_strategy(bad)


def test_compile_endpoint_validates_json_and_csrf():
    import django

    django.setup()
    from django.test import Client
    from django.test.utils import override_settings

    with override_settings(ALLOWED_HOSTS=["testserver"]):
        client = Client(enforce_csrf_checks=True)
        assert (
            client.post(
                "/api/strategy/compile/",
                json.dumps({"source": SOURCE}),
                content_type="application/json",
            ).status_code
            == 403
        )
        client.get("/playground/")
        token = client.cookies["csrftoken"].value
        response = client.post(
            "/api/strategy/compile/",
            json.dumps({"source": SOURCE}),
            content_type="application/json",
            HTTP_X_CSRFTOKEN=token,
        )
        assert response.status_code == 200
        assert response.json()["artifact"] == compile_strategy(SOURCE)
        bad = client.post(
            "/api/strategy/compile/",
            json.dumps({"source": "bad"}),
            content_type="application/json",
            HTTP_X_CSRFTOKEN=token,
        )
        assert bad.status_code == 400
        assert bad.json()["line"] == 1


def test_technical_indicators_and_warmup():
    header = 'strategy "technical"\nmarket prediction\nassets BTC\ncontract_duration 15m\npyramiding false\n'

    def check(indicator, condition, values):
        source = header + f"when {indicator} {condition}:\n    buy yes 1 contracts market\n"
        history = [(i * 60 + 59, {"spot.mid": v}) for i, v in enumerate(values[:-1])]
        snapshot = {"time": (len(values) - 1) * 60 + 10, "spot.mid": values[-1]}
        return evaluate(compile_strategy(source), snapshot, history)

    assert check("rsi(spot.mid, 2m)", "> 99", [100, 101, 102])
    assert check("rsi(spot.mid, 2m)", "== 50", [100, 100, 100])
    assert check("ema(spot.mid, 3m)", "> strike", [100, 101, 102]) == []  # missing strike
    assert check("bb_upper(spot.mid, 3m)", "> spot.mid", [100, 101, 102])
    assert check("bb_lower(spot.mid, 3m)", "< spot.mid", [100, 101, 102])
    assert check("volatility(spot.mid, 2m)", "> 0%", [100, 110, 110])
    assert not check("rsi(spot.mid, 3m)", "> 0", [100, 101, 102])
