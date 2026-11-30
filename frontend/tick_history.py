"""Causal indexed history for tick replay; times are recorder milliseconds."""

import itertools
import json
import math
import statistics

import numpy as np


class TickSeries:
    def __init__(self, times, fields):
        self.times = np.asarray(times, dtype="int64")
        self.fields = {}
        for name, values in fields.items():
            data = np.asarray(values, dtype="float64")
            valid = np.flatnonzero(np.isfinite(data))
            t, v = self.times[valid], data[valid]
            sums = np.concatenate(([0.0], np.cumsum(v)))
            # Last real observation per completed UTC minute.
            minutes = {}
            for timestamp, value in zip(t, v):
                minutes[int(timestamp // 60000)] = float(value)
            self.fields[name] = (valid, t, v, sums, minutes)
        self.cache = {}
        self.derived = {}

    def indicator(self, op, field, window, now_ms, upto, current):
        valid, times, values, sums, minutes = self.fields[field]
        count = np.searchsorted(valid, upto, side="right")
        if not count:
            return None
        start_ms = now_ms - window * 1000
        prior_start = np.searchsorted(times[:count], start_ms, side="right")
        if op == "percent_change":
            if not prior_start:
                return None
            earlier = values[prior_start - 1]
            return None if earlier == 0 else float((current / earlier - 1) * 100)
        if op == "sma":
            if not prior_start:
                return None
            left = np.searchsorted(times[:count], start_ms, side="left")
            right = np.searchsorted(times[:count], now_ms, side="left")
            return float((sums[right] - sums[left] + current) / (right - left + 1))
        n = int(window // 60)
        minute = now_ms // 60000
        # At least one real update from this feed must exist in the current minute.
        if times[count - 1] // 60000 != minute:
            return None
        key = (op, field, n, minute)
        if key not in self.cache:
            needed = n if op in ("rsi", "volatility") else n - 1
            prev = [minutes.get(i) for i in range(minute - needed, minute)]
            self.cache[key] = None if any(v is None for v in prev) else prev
        prev = self.cache[key]
        if prev is None:
            return None
        # The windows are bounded to 24 hours; completed-minute inputs are cached.
        data = [*prev, current]
        if op == "ema":
            alpha = 2 / (n + 1)
            result = data[0]
            for value in data[1:]:
                result += alpha * (value - result)
            return result
        if op in ("bb_upper", "bb_lower"):
            return statistics.fmean(data) + (2 if op == "bb_upper" else -2) * statistics.pstdev(
                data
            )
        changes = [b - a for a, b in itertools.pairwise(data)]
        if op == "rsi":
            gains = sum(max(v, 0) for v in changes) / n
            losses = sum(max(-v, 0) for v in changes) / n
            return (
                50.0
                if not gains and not losses
                else 100.0
                if not losses
                else 100 - 100 / (1 + gains / losses)
            )
        if any(v <= 0 for v in data):
            return None
        result = statistics.pstdev((b / a - 1) * 100 for a, b in itertools.pairwise(data))
        return result if math.isfinite(result) else None


class TickHistory:
    def __init__(self, spot, quote):
        self.spot, self.quote = spot, quote
        self.spot_index = self.quote_index = -1
        self.derived = {}

    def indicator(self, op, field, window, now, current):
        source, index = (
            (self.spot, self.spot_index)
            if field.startswith("spot.")
            else (self.quote, self.quote_index)
        )
        return source.indicator(op, field, window, round(now * 1000), index, current)

    def indicator_expression(self, op, expression, window, now, current):
        key = json.dumps(expression, sort_keys=True, separators=(",", ":"))
        if key not in self.derived:
            names = []

            def collect(node):
                if node["op"] == "field":
                    names.append(node["name"])
                elif node["op"] in ("add", "sub", "mul", "div"):
                    collect(node["left"])
                    collect(node["right"])

            collect(expression)
            spot = names[0].startswith("spot.")
            source = self.spot if spot else self.quote

            def calculate(node):
                if node["op"] == "literal":
                    return node["value"]
                if node["op"] == "field":
                    valid, _, values, _, _ = source.fields[node["name"]]
                    result = np.full(len(source.times), np.nan)
                    result[valid] = values
                    return result
                left, right = calculate(node["left"]), calculate(node["right"])
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    return {
                        "add": np.add,
                        "sub": np.subtract,
                        "mul": np.multiply,
                        "div": np.divide,
                    }[node["op"]](left, right)

            if key not in source.derived:
                source.derived[key] = TickSeries(source.times, {"value": calculate(expression)})
            self.derived[key] = (source.derived[key], spot)
        series, spot = self.derived[key]
        return series.indicator(
            op,
            "value",
            window,
            round(now * 1000),
            self.spot_index if spot else self.quote_index,
            current,
        )
