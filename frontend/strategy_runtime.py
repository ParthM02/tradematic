"""Evaluate compiled strategies on provided snapshots; never sends orders."""

import itertools
import math
import operator
import statistics

from frontend.strategy_language import compile_strategy

OPS = {
    "lt": operator.lt,
    "le": operator.le,
    "gt": operator.gt,
    "ge": operator.ge,
    "eq": operator.eq,
    "ne": operator.ne,
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
}


def derived_value(node, fields):
    op = node["op"]
    if op == "literal":
        return node["value"]
    if op == "field":
        return fields.get(node["name"])
    a, b = derived_value(node["left"], fields), derived_value(node["right"], fields)
    if a is None or b is None or (op == "div" and b == 0):
        return None
    value = OPS[op](a, b)
    return value if math.isfinite(value) else None


def indicator_value(op, expression, window, now, current, history):
    """Reference causal indicator calculation over one feed's observations."""
    samples = [(t, value) for t, fields in history if t <= now if (value := derived_value(expression, fields)) is not None]
    start = now - window
    if op in ("ema", "rsi", "bb_upper", "bb_lower", "volatility"):
        n = int(window // 60)
        current_minute = int(now // 60)
        closes = {}
        for t, value in samples:
            minute = int(t // 60)
            if minute < current_minute:
                closes[minute] = value
        count = n + 1 if op in ("rsi", "volatility") else n
        minutes = list(range(current_minute - count + 1, current_minute))
        if any(minute not in closes for minute in minutes):
            return None
        values = [closes[minute] for minute in minutes] + [current]
        if op == "ema":
            alpha = 2 / (n + 1)
            result = values[0]
            for value in values[1:]:
                result += alpha * (value - result)
            return result
        if op in ("bb_upper", "bb_lower"):
            mean = statistics.fmean(values)
            deviation = statistics.pstdev(values)
            return mean + (2 if op == "bb_upper" else -2) * deviation
        changes = [b - a for a, b in itertools.pairwise(values)]
        if op == "rsi":
            gains = sum(max(change, 0) for change in changes) / n
            losses = sum(max(-change, 0) for change in changes) / n
            if not gains and not losses:
                return 50.0
            return 100.0 if not losses else 100 - 100 / (1 + gains / losses)
        if any(value <= 0 for value in values):
            return None
        result = statistics.pstdev((b / a - 1) * 100 for a, b in itertools.pairwise(values))
        return result if math.isfinite(result) else None
    if op == "percent_change":
        earlier = next((value for t, value in reversed(samples) if t <= start), None)
        return None if earlier in (None, 0) else (current / earlier - 1) * 100
    within = [value for t, value in samples if start <= t < now]
    if not any(t <= start for t, _ in samples):
        return None
    return sum([*within, current]) / (len(within) + 1)


def validate_artifact(artifact):
    """Reject changed, incompatible or malformed artifacts before interpreting them."""
    if not isinstance(artifact, dict) or not isinstance(artifact.get("source"), str):
        raise TypeError("Invalid strategy artifact.")
    if (compile_strategy(artifact["source"]) != artifact
            and compile_strategy(artifact["source"], legacy_name=True) != artifact):
        raise ValueError("Strategy artifact does not match its source or hash.")
    return artifact


def evaluate(artifact, snapshot, history, outstanding=False):
    """Return order intents for one snapshot. History contains (timestamp_seconds, fields).

    `history` must be sorted and contain only observations up to snapshot['time'].
    No order is sent; order lifetime and exchange execution belong to a future adapter.
    Missing indicator samples propagate as unavailable. SMA is observation-weighted.
    """
    validate_artifact(artifact)
    now = snapshot["time"]
    if any(t > now for t, _ in history) or any(
        history[i][0] > history[i + 1][0] for i in range(len(history) - 1)
    ):
        raise ValueError("History must be ordered and contain no future observations.")
    return evaluate_validated(artifact, snapshot, history, outstanding)


def evaluate_validated(artifact, snapshot, history, outstanding=False):
    """Evaluate an already validated artifact with ordered, causal history."""
    now = snapshot["time"]
    variables = {}

    def eval_node(node):
        op = node["op"]
        if op == "literal":
            return node["value"]
        if op == "field":
            return snapshot.get(node["name"])
        if op == "variable":
            return variables.get(node["name"])
        if op in ("percent_change", "sma", "ema", "rsi", "bb_upper", "bb_lower", "volatility"):
            field_node = node["field"]
            direct = field_node["op"] == "field"
            field = field_node["name"] if direct else "_derived"
            current = derived_value(field_node, snapshot)
            if current is None:
                return None
            if hasattr(history, "indicator"):
                if direct:
                    return history.indicator(op, field, node["window_seconds"], now, current)
                return history.indicator_expression(
                    op, field_node, node["window_seconds"], now, current
                )
            if op in ("ema", "rsi", "bb_upper", "bb_lower", "volatility"):

                def field_names(value):
                    if value["op"] == "field":
                        return {value["name"]}
                    if value["op"] == "literal":
                        return set()
                    return field_names(value["left"]) | field_names(value["right"])

                if field_names(field_node) & set(snapshot.get("_stale_fields", ())):
                    return None
            return indicator_value(op, field_node, node["window_seconds"], now, current, history)
        if op in ("and", "or"):
            values = [eval_node(item) for item in node["args"]]
            if op == "and":
                return False if False in values else (None if None in values else True)
            return True if True in values else (None if None in values else False)
        a, b = eval_node(node["left"]), eval_node(node["right"])
        if a is None or b is None or (op == "div" and b == 0):
            return None
        result = OPS[op](a, b)
        return None if isinstance(result, (int, float)) and not math.isfinite(result) else result

    for definition in artifact["strategy"]["definitions"]:
        variables[definition["name"]] = eval_node(definition["expression"])
    if outstanding and not artifact["strategy"]["pyramiding"]:
        return []
    intents = [
        rule["action"].copy()
        for rule in artifact["strategy"]["rules"]
        if eval_node(rule["condition"]) is True
    ]
    return intents if artifact["strategy"]["pyramiding"] else intents[:1]
