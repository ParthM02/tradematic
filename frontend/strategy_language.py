"""Restricted prediction strategy compiler and portable v1 artifact."""

import ast
import hashlib
import json
import math
import re
import textwrap

MAX_SOURCE = 16000
FIELDS = {
    "elapsed": "duration",
    "remaining": "duration",
    "spot.mid": "spot",
    "spot.bid": "spot",
    "spot.ask": "spot",
    "yes.bid": "contract",
    "yes.ask": "contract",
    "yes.spread": "contract",
    "no.bid": "contract",
    "no.ask": "contract",
    "no.spread": "contract",
    "strike": "spot",
    "position.yes_qty": "number",
    "position.no_qty": "number",
    "position.yes_avg": "contract",
    "position.no_avg": "contract",
    "position.yes_pnl": "usd",
    "position.no_pnl": "usd",
    "orders.open": "number",
    "orders.submitted": "number",
    "portfolio.equity": "usd",
    "portfolio.cash": "usd",
}


class StrategyError(ValueError):
    def __init__(self, line, message, column=1):
        self.line, self.column, self.message = line, column, message
        super().__init__(f"Line {line}, column {column}: {message}")


def expression(text, line, variables, functions=None, definitions=None):
    # Unit wrappers are parsed as AST calls and never executed as Python.
    text = re.sub(
        r"(?<![\w.])(\d+(?:\.\d+)?)(usd|m|s|c|%)(?![\w])",
        lambda m: f'__unit__({m[1]}, "{m[2]}")',
        text,
    )
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise StrategyError(line, "Invalid expression.", exc.offset or 1) from exc
    count = sum(1 for _ in ast.walk(tree))
    if count > 150:
        raise StrategyError(line, "Expression is too complex.")

    functions = functions or {}
    definitions = definitions or {}
    bindings = []
    calls = []

    def build(node, depth=0):
        if depth > 20:
            raise StrategyError(line, "Expression is too deeply nested.")

        def child(value):
            return build(value, depth + 1)

        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            if abs(node.value) > 1e12 or not math.isfinite(node.value):
                raise StrategyError(line, "Number is outside the supported range.")
            return {"op": "literal", "type": "number", "value": node.value}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            value = child(node.operand)
            if value["type"] == "bool":
                raise StrategyError(line, "Negation requires a numeric value.")
            if value["op"] == "literal":
                return {**value, "value": -value["value"]}
            return {
                "op": "sub",
                "type": value["type"],
                "left": {"op": "literal", "type": value["type"], "value": 0},
                "right": value,
            }
        if isinstance(node, ast.Name) and bindings and node.id in bindings[-1]:
            return bindings[-1][node.id]
        if isinstance(node, ast.Name) and node.id in variables:
            return {"op": "variable", "type": variables[node.id], "name": node.id}
        if isinstance(node, ast.Name) and node.id in FIELDS:
            return {"op": "field", "type": FIELDS[node.id], "name": node.id}
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            name = node.value.id + "." + node.attr
            if name in FIELDS:
                return {"op": "field", "type": FIELDS[name], "name": name}
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if name in functions:
                params, body = functions[name]
                if len(node.args) != len(params):
                    raise StrategyError(line, f"{name} expects {len(params)} arguments.")
                if name in calls or len(calls) >= 8:
                    raise StrategyError(
                        line, "Recursive or deeply nested functions are not supported."
                    )
                args = [child(arg) for arg in node.args]
                calls.append(name)
                bindings.append(dict(zip(params, args)))
                try:
                    return build(body, depth + 1)
                finally:
                    bindings.pop()
                    calls.pop()
            if (
                name == "__unit__"
                and len(node.args) == 2
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[1], ast.Constant)
            ):
                value, unit = node.args[0].value, node.args[1].value
                if (
                    not isinstance(value, (int, float))
                    or abs(value) > 1e9
                    or not math.isfinite(value)
                ):
                    raise StrategyError(line, "Unit value is outside the supported range.")
                unit_map = {
                    "m": ("duration", 60),
                    "s": ("duration", 1),
                    "c": ("contract", 0.01),
                    "%": ("percent", 1),
                    "usd": ("usd", 1),
                }
                if unit not in unit_map:
                    raise StrategyError(line, "Unknown unit.")
                typ, factor = unit_map[unit]
                return {"op": "literal", "type": typ, "value": value * factor}
            if (
                name
                in ("percent_change", "sma", "ema", "rsi", "bb_upper", "bb_lower", "volatility")
                and len(node.args) == 2
            ):
                field, window = child(node.args[0]), child(node.args[1])

                expanded_nodes = 0

                def expand(value):
                    nonlocal expanded_nodes
                    expanded_nodes += 1
                    if expanded_nodes > 4096:
                        raise StrategyError(line, "Expanded expression is too complex.")
                    if value["op"] == "variable":
                        return expand(definitions[value["name"]])
                    if value["op"] in ("add", "sub", "mul", "div"):
                        return {
                            **value,
                            "left": expand(value["left"]),
                            "right": expand(value["right"]),
                        }
                    return value

                field = expand(field)

                def sources(value):
                    if value["op"] == "field" and value["name"].startswith(
                        ("spot.", "yes.", "no.")
                    ):
                        return {"spot" if value["name"].startswith("spot.") else "book"}
                    if value["op"] == "literal":
                        return set()
                    if value["op"] in ("add", "sub", "mul", "div"):
                        return sources(value["left"]) | sources(value["right"])
                    return {"unsupported"}

                if (
                    sources(field) not in ({"spot"}, {"book"})
                    or field["type"] not in ("spot", "contract")
                    or window["op"] != "literal"
                    or window["type"] != "duration"
                    or not 0 < window["value"] <= 86400
                ):
                    raise StrategyError(
                        line,
                        f"{name} expects a same-feed price expression and a duration up to 24 hours.",
                    )
                if name in ("ema", "rsi", "bb_upper", "bb_lower", "volatility") and (
                    window["value"] < 120 or window["value"] % 60 != 0
                ):
                    raise StrategyError(
                        line, f"{name} requires a whole-minute duration of at least 2m."
                    )
                output_type = (
                    "number"
                    if name == "rsi"
                    else "percent"
                    if name in ("percent_change", "volatility")
                    else field["type"]
                )
                return {
                    "op": name,
                    "type": output_type,
                    "field": field,
                    "window_seconds": window["value"],
                }
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            operands = [child(v) for v in node.values]
            if any(v["type"] != "bool" for v in operands):
                raise StrategyError(line, "Boolean operators require conditions.")
            return {
                "op": "and" if isinstance(node.op, ast.And) else "or",
                "type": "bool",
                "args": operands,
            }
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            a, b = child(node.left), child(node.comparators[0])
            ops = {
                ast.Lt: "lt",
                ast.LtE: "le",
                ast.Gt: "gt",
                ast.GtE: "ge",
                ast.Eq: "eq",
                ast.NotEq: "ne",
            }
            if type(node.ops[0]) not in ops or a["type"] != b["type"] or a["type"] == "bool":
                raise StrategyError(line, "Compare values with matching units.")
            return {"op": ops[type(node.ops[0])], "type": "bool", "left": a, "right": b}
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            a, b = child(node.left), child(node.right)
            if a["type"] != b["type"] or a["type"] == "bool":
                raise StrategyError(line, "Arithmetic requires matching units.")
            return {
                "op": "add" if isinstance(node.op, ast.Add) else "sub",
                "type": a["type"],
                "left": a,
                "right": b,
            }
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
            a, b = child(node.left), child(node.right)
            if isinstance(node.op, ast.Mult):
                if a["type"] == "number" and b["type"] != "bool":
                    typ = b["type"]
                elif b["type"] == "number" and a["type"] != "bool":
                    typ = a["type"]
                else:
                    raise StrategyError(line, "Multiplication requires a unitless operand.")
            elif b["type"] == "number" and a["type"] != "bool":
                typ = a["type"]
            elif a["type"] == b["type"] and a["type"] != "bool":
                typ = "number"
            else:
                raise StrategyError(line, "Division requires a unitless divisor or matching units.")
            return {
                "op": "mul" if isinstance(node.op, ast.Mult) else "div",
                "type": typ,
                "left": a,
                "right": b,
            }
        raise StrategyError(
            line, "Unsupported expression or unknown name.", getattr(node, "col_offset", 0) + 1
        )

    result = build(tree.body)
    stack = [result]
    count = 0
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            count += 1
            if count > 4096:
                raise StrategyError(line, "Expanded expression is too complex.")
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return result


def compile_strategy(source, *, legacy_name=False):
    if not isinstance(source, str) or len(source.encode("utf-8")) > MAX_SOURCE:
        raise StrategyError(1, "Script must be text of at most 16 KB.")
    declarations = {}
    variables = {}
    definitions = []
    definition_nodes = {}
    functions = {}

    def validate_function_body(node, params, line):
        # Type checking is done at each call; structural validation also covers unused functions.
        if isinstance(node, ast.Constant):
            if (
                isinstance(node.value, (int, float))
                and not isinstance(node.value, bool)
                and abs(node.value) <= 1e12
                and math.isfinite(node.value)
            ):
                return
            raise StrategyError(line, "Unsupported function literal.")
        if isinstance(node, ast.Name) and (
            node.id in params or node.id in variables or node.id in FIELDS
        ):
            return
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id + "." + node.attr in FIELDS
        ):
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if (
                name == "__unit__"
                and len(node.args) == 2
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[0].value, (int, float))
                and not isinstance(node.args[0].value, bool)
                and 0 <= node.args[0].value <= 1e9
                and node.args[1].value in ("usd", "m", "s", "c", "%")
            ):
                return
            expected = (
                len(functions[name][0])
                if name in functions
                else 2
                if name
                in ("percent_change", "sma", "ema", "rsi", "bb_upper", "bb_lower", "volatility")
                else None
            )
            if expected is not None and len(node.args) == expected:
                for arg in node.args:
                    validate_function_body(arg, params, line)
                return
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            validate_function_body(node.operand, params, line)
            return
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
        ):
            validate_function_body(node.left, params, line)
            validate_function_body(node.right, params, line)
            return
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            for value in node.values:
                validate_function_body(value, params, line)
            return
        if (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and isinstance(node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq))
        ):
            validate_function_body(node.left, params, line)
            validate_function_body(node.comparators[0], params, line)
            return
        raise StrategyError(line, "Unsupported expression or unknown name in function.")

    rules = []
    pending = None
    lines = source.splitlines()
    expanded_lines = []
    cursor = 0
    while cursor < len(lines):
        raw = lines[cursor]
        match = (
            re.fullmatch(r"for ([a-z_][a-z_0-9]*) in (\d+)\.\.(\d+):", raw.strip())
            if not raw.startswith((" ", "\t"))
            else None
        )
        if not match:
            expanded_lines.append((cursor + 1, raw))
            cursor += 1
            continue
        name, first, last = match.groups()
        if len(first) > 5 or len(last) > 5:
            raise StrategyError(cursor + 1, "Loop bounds are outside the supported range.")
        first, last = int(first), int(last)
        if last < first or last - first >= 16 or last > 10000:
            raise StrategyError(
                cursor + 1, "Loop bounds must be increasing integers with at most 16 iterations."
            )
        loop_line = cursor + 1
        cursor += 1
        body = []
        while cursor < len(lines) and (
            not lines[cursor].strip() or lines[cursor].startswith((" ", "\t"))
        ):
            body.append((cursor + 1, lines[cursor]))
            cursor += 1
        if not any(value.strip() for _, value in body):
            raise StrategyError(loop_line, "Loop requires an indented rule.")
        normalized = textwrap.dedent("\n".join(value for _, value in body)).splitlines()
        if any(
            value.strip()
            and not value.startswith((" ", "\t"))
            and not value.startswith(("when ", "#"))
            for value in normalized
        ):
            raise StrategyError(loop_line, "Loops may contain only rules.")
        for value in range(first, last + 1):
            expanded_lines.extend(
                (body[i][0], entry.replace("{" + name + "}", str(value)))
                for i, entry in enumerate(normalized)
            )
            if len(expanded_lines) > 2000:
                raise StrategyError(loop_line, "Expanded script is too large.")
    logical_lines = []
    index = 0
    while index < len(expanded_lines):
        start, raw = expanded_lines[index]
        if raw.strip().startswith("when ") and not raw.strip().endswith(":"):
            parts = [raw.strip()]
            while index + 1 < len(expanded_lines) and not parts[-1].endswith(":"):
                index += 1
                continuation_line, continuation_raw = expanded_lines[index]
                continuation = continuation_raw.strip()
                if not continuation or continuation.startswith("#"):
                    continue
                if not continuation_raw.startswith((" ", "\t")):
                    raise StrategyError(
                        continuation_line, "A continued condition must be indented."
                    )
                parts.append(continuation)
            raw = " ".join(parts)
        logical_lines.append((start, raw))
        index += 1
    for index, raw in logical_lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if pending:
            match = re.fullmatch(
                r"buy (yes|no) ([1-9]\d*) contracts (market|limit(?: \d+(?:\.\d+)?c)?)", line
            )
            if not raw.startswith((" ", "\t")) or not match:
                raise StrategyError(
                    index,
                    "Expected an indented buy order: buy yes 1 contracts market or limit 60c.",
                )
            side, qty, order = match.groups()
            if len(qty) > 5:
                raise StrategyError(index, "Order quantity cannot exceed 10,000.")
            qty = int(qty)
            if qty > 10000:
                raise StrategyError(index, "Order quantity cannot exceed 10,000.")
            parts = order.split()
            price = float(parts[1][:-1]) / 100 if len(parts) == 2 else None
            if parts[0] == "limit" and (price is None or not 0 < price < 1):
                raise StrategyError(index, "Limit price must be between 0c and 100c.")
            rules.append(
                {
                    "condition": pending,
                    "action": {
                        "side": side,
                        "quantity": qty,
                        "order_type": parts[0],
                        **({"limit_price": price} if price is not None else {}),
                    },
                }
            )
            pending = None
            continue
        if raw.startswith((" ", "\t")):
            raise StrategyError(index, "Unexpected indentation.")
        if line.startswith("when ") and line.endswith(":"):
            if len(rules) >= 20:
                raise StrategyError(index, "At most 20 rules are supported.")
            pending = expression(line[5:-1], index, variables, functions, definition_nodes)
            if pending["type"] != "bool":
                raise StrategyError(index, "A when rule requires a condition.")
            continue
        match = re.fullmatch(r"let ([a-z_][a-z_0-9]*) = (.+)", line)
        if match:
            name, value = match.groups()
            if (
                name in variables
                or name in FIELDS
                or name in ("yes", "no", "spot", "position", "orders", "portfolio")
                or name in functions
                or len(variables) >= 32
            ):
                raise StrategyError(index, "Duplicate, reserved, or too many variables.")
            node = expression(value, index, variables, functions, definition_nodes)
            variables[name] = node["type"]
            definition_nodes[name] = node
            definitions.append({"name": name, "expression": node})
            continue
        match = re.fullmatch(r"fn ([a-z_][a-z_0-9]*)\(([^)]*)\) = (.+)", line)
        if match:
            name, params_text, body_text = match.groups()
            params = [p.strip() for p in params_text.split(",")] if params_text.strip() else []
            if (
                name in functions
                or name in variables
                or name in FIELDS
                or name
                in (
                    "__unit__",
                    "percent_change",
                    "sma",
                    "ema",
                    "rsi",
                    "bb_upper",
                    "bb_lower",
                    "volatility",
                )
                or len(functions) >= 16
                or len(params) > 8
                or len(set(params)) != len(params)
                or any(not re.fullmatch(r"[a-z_][a-z_0-9]*", p) for p in params)
            ):
                raise StrategyError(
                    index, "Invalid, duplicate, or too many function names or parameters."
                )
            body_text = re.sub(
                r"(?<![\w.])(\d+(?:\.\d+)?)(usd|m|s|c|%)(?![\w])",
                lambda m: f'__unit__({m[1]}, "{m[2]}")',
                body_text,
            )
            try:
                body = ast.parse(body_text, mode="eval").body
            except SyntaxError as exc:
                raise StrategyError(index, "Invalid function expression.", exc.offset or 1) from exc
            if sum(1 for _ in ast.walk(body)) > 150:
                raise StrategyError(index, "Function expression is too complex.")
            validate_function_body(body, set(params), index)
            functions[name] = (params, body)
            continue
        key, sep, value = line.partition(" ")
        if (
            key
            not in (
                "strategy",
                "market",
                "assets",
                "contract_duration",
                "pyramiding",
                "max_exposure",
                "max_daily_loss",
                "max_orders_per_contract",
            )
            or not sep
            or key in declarations
        ):
            raise StrategyError(index, "Unknown or duplicate declaration.")
        declarations[key] = value.strip()
    if pending:
        raise StrategyError(len(lines), "Rule needs an indented buy order.")
    if not {"strategy", "market", "assets", "contract_duration", "pyramiding"} <= set(declarations):
        raise StrategyError(
            1, "Declare strategy, market, assets, contract_duration, and pyramiding."
        )
    try:
        name = json.loads(declarations["strategy"])
    except (ValueError, TypeError) as exc:
        raise StrategyError(1, "Strategy name must be quoted.") from exc
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 80:
        raise StrategyError(1, "Strategy name must be 1–80 characters.")
    assets = [a.strip() for a in declarations["assets"].split(",")]
    if (
        not assets
        or len(set(assets)) != len(assets)
        or any(a not in ("BTC", "ETH", "SOL") for a in assets)
    ):
        raise StrategyError(1, "Assets must be unique BTC, ETH, or SOL.")
    if (
        declarations["market"] != "prediction"
        or declarations["contract_duration"] not in ("15m", "hourly")
        or declarations["pyramiding"] not in ("true", "false")
        or not rules
    ):
        raise StrategyError(
            1,
            "Use prediction, duration 15m or hourly, pyramiding true or false, and at least one rule.",
        )
    risk = {}
    for risk_name in ("max_exposure", "max_daily_loss"):
        if risk_name in declarations:
            match = re.fullmatch(r"(\d+(?:\.\d+)?)usd", declarations[risk_name])
            if not match or not 0 < float(match[1]) <= 10000000:
                raise StrategyError(1, f"{risk_name} must be a positive dollar value such as 100usd.")
            risk[risk_name] = float(match[1])
    if "max_orders_per_contract" in declarations:
        value = declarations["max_orders_per_contract"]
        if not re.fullmatch(r"[1-9]\d*", value) or len(value) > 6 or int(value) > 100000:
            raise StrategyError(1, "max_orders_per_contract must be an integer from 1 to 100000.")
        risk["max_orders_per_contract"] = int(value)
    definition = {
        "schema_version": 1,
        "language": "tradematic-script",
        "language_version": 1,
        "strategy": {
            "name": "max_daily_loss" if legacy_name else name,
            "market": "prediction",
            "assets": assets,
            "contract_duration": declarations["contract_duration"],
            "pyramiding": declarations["pyramiding"] == "true",
            "definitions": definitions,
            "rules": rules,
        },
        "source": source,
    }
    if risk:
        definition["strategy"]["risk"] = risk
    canonical = json.dumps(
        definition, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return {**definition, "sha256": hashlib.sha256(canonical).hexdigest()}
