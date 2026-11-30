"""Translate prediction builder settings into the same script used by replay."""

import json
import math


def builder_source(q):
    name = q.get("strategy_name", "Easy builder").strip()
    if not name or len(name) > 80 or any(ord(c) < 32 for c in name):
        raise ValueError("Enter a strategy name of up to 80 characters.")
    assets = q.getlist("asset")
    if (
        not assets
        or len(set(assets)) != len(assets)
        or any(x not in ("BTC", "ETH", "SOL") for x in assets)
    ):
        raise ValueError("Select at least one unique valid asset.")
    duration = q.get("duration", "15m")
    side = q.get("side", "favorite")
    basis = q.get("entry_basis", "after_open")
    if (
        duration not in ("15m", "hourly")
        or side not in ("yes", "no", "favorite", "underdog")
        or basis not in ("after_open", "before_close")
    ):
        raise ValueError("Invalid contract or entry selection.")

    def number(name, default, minimum, maximum, integer=False):
        v = float(q.get(name, default))
        if not math.isfinite(v) or not minimum <= v <= maximum or (integer and not v.is_integer()):
            raise ValueError(f"Invalid {name.replace('_', ' ')}.")
        return int(v) if integer else v

    entry = number("entry_minute", 5, 1, 14 if duration == "15m" else 59, True)
    low = number("min_price", 20, 0, 100)
    high = number("max_price", 80, 0, 100)
    spread = number("max_spread", 100, 0, 100)
    qty = number("contracts", 1, 1, 10000, True)
    if low > high:
        raise ValueError("Minimum ask must not exceed maximum ask.")
    if high == 0:
        raise ValueError("Maximum ask must be greater than zero.")
    exposure = number("max_exposure", 0, 0, 10000000)
    loss = number("max_daily_loss", 0, 0, 10000000)
    count = number("max_orders_per_contract", 0, 0, 100000, True)
    time_condition = f"elapsed >= {entry}m" if basis == "after_open" else f"remaining <= {entry}m"
    sides = [side] if side in ("yes", "no") else ["yes", "no"]
    rules = []
    for selected in sides:
        other = "no" if selected == "yes" else "yes"
        choose = (
            f" and {selected}.bid {('>=' if selected == 'yes' else '>') if side == 'favorite' else ('<' if selected == 'yes' else '<=')} {other}.bid"
            if side in ("favorite", "underdog")
            else ""
        )
        order = f"limit {high:g}c" if 0 < high < 100 else "market"
        rules.append(
            f"when {time_condition} and {selected}.ask >= {low:g}c and {selected}.ask <= {high:g}c and {selected}.spread <= {spread:g}c{choose}:\n    buy {selected} {qty} contracts {order}"
        )
    risk = "".join(
        f"{key} {value:g}usd\n"
        for key, value in [("max_exposure", exposure), ("max_daily_loss", loss)]
        if value
    )
    if count:
        risk += f"max_orders_per_contract {count}\n"
    return (
        f'strategy {json.dumps(name, ensure_ascii=True)}\nmarket prediction\nassets {", ".join(assets)}\ncontract_duration {duration}\npyramiding false\n{risk}\n'
        + "\n\n".join(rules)
        + "\n"
    )
