"""Replay a smaller opposite-side copy of a Polymarket wallet's 15-minute fills."""

import argparse
import json
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .polymarket_wallet import activity, buy_rows, fetch, payout_vector, resolutions

GAMMA = "https://gamma-api.polymarket.com"
OPENING_FEE = 0.02
SCALES = (0.001, 0.005, 0.01)


def minimum_orders(conditions):
    result = {}
    for start in range(0, len(conditions), 50):
        rows = fetch(
            "markets",
            {"condition_ids": conditions[start : start + 50], "closed": "any", "limit": 50},
            base=GAMMA,
        )
        result.update({m["conditionId"].lower(): float(m["orderMinSize"]) for m in rows})
    if set(conditions) != result.keys() or any(
        not np.isfinite(s) or s <= 0 for s in result.values()
    ):
        raise ValueError("Missing or invalid market minimum order sizes")
    return result


def settlement_clock(value):
    if str(value).isdigit():
        return int(value)
    when = datetime.fromisoformat(value)
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return int(when.timestamp())


def simulate(buys, settlements, scale, *, minimums=False, bankroll=None, accumulate=False):
    positions = defaultdict(lambda: [0.0, 0.0])
    pending = defaultdict(float)
    market_costs = defaultdict(float)
    count = too_small = insufficient_cash = 0
    costs = flow = lowest_flow = outstanding = max_outstanding = 0.0
    events = [(row.timestamp, False, row) for row in buys.itertuples(index=False)]
    events.extend((when, True, key) for key, (when, _) in settlements.items())
    # Debit a buy before crediting a settlement reported in the same second.
    events.sort(key=lambda x: (x[0], x[1]))
    for ts, is_settlement, event in events:
        if is_settlement:
            shares, paid = positions.pop(event, (0.0, 0.0))
            if shares:
                proceeds = settlements[event][1] * shares
                flow += proceeds
                outstanding -= paid
            continue
        key = event.condition_id, event.token_id
        if key in settlements and ts > settlements[key][0]:
            raise ValueError("Buy follows its reported settlement")
        shares = event.size * scale
        if accumulate:
            pending[key] += shares
            shares = pending[key]
        if minimums:
            shares = np.floor(shares * 100 + 1e-9) / 100
            if shares < event.minimum:
                too_small += 1
                continue
        cost = shares * (1 - event.price + OPENING_FEE)
        if bankroll is not None and bankroll + flow + 1e-9 < cost:
            insufficient_cash += 1
            continue
        if accumulate:
            pending[key] -= shares
        count += 1
        costs += cost
        flow -= cost
        lowest_flow = min(lowest_flow, flow)
        outstanding += cost
        max_outstanding = max(max_outstanding, outstanding)
        bought = positions[key]
        bought[0] += shares
        bought[1] += cost
        market_costs[event.condition_id] += cost
    net = flow + outstanding
    settled_cost = costs - outstanding
    return {
        "eligible_fills": len(buys),
        "copied_fills": count,
        "markets": len(market_costs),
        "below_minimum": too_small,
        "insufficient_cash": insufficient_cash,
        "turnover": costs,
        "max_per_market": max(market_costs.values(), default=0),
        "median_per_market": float(np.median(list(market_costs.values()))) if market_costs else 0,
        "peak_unsettled_cost": max_outstanding,
        "starting_cash_needed": -lowest_flow,
        "unresolved_cost": max(0, outstanding),
        "net_pnl": net,
        "roi": net / settled_cost if settled_cost > 1e-9 else np.nan,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path, help="prior wallet report directory")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bankroll", default=25.0, type=float)
    parser.add_argument("--copy-pct", type=float, action="append", help="percentage of each fill")
    args = parser.parse_args()
    if args.output.exists() or not np.isfinite(args.bankroll) or args.bankroll <= 0:
        parser.error("select a new output directory and a positive finite bankroll")
    if args.copy_pct and any(not 0 < percent <= 100 for percent in args.copy_pct):
        parser.error("copy percentages must be greater than zero and at most 100")
    scales = [percent / 100 for percent in args.copy_pct] if args.copy_pct else SCALES
    meta = json.loads((args.report / "run.json").read_text())
    as_of = datetime.fromisoformat(meta["as_of"])
    zone = ZoneInfo(meta["timezone"])
    first = datetime.fromisoformat(meta["first_entry_date"]).replace(tzinfo=zone)
    today = datetime.fromisoformat(meta["today"]).replace(tzinfo=zone)
    raw = activity(meta["wallet"], int(first.timestamp()), int(today.timestamp()) - 1)
    low_cutoff, high_cutoff = meta["low_below"], meta["high_from"]
    buys = buy_rows(raw, re.compile(r"-15m-\d+$", re.IGNORECASE))
    buys = buys.loc[buys.price.lt(high_cutoff)].iloc[::-1]
    conditions = sorted(buys.condition_id.unique())
    print(
        f"Loaded {len(buys):,} buys below {high_cutoff * 100:g}¢ from "
        f"{len(conditions):,} 15-minute markets",
        flush=True,
    )
    mins = minimum_orders(conditions)
    resolved = resolutions(conditions)
    official = {key: payout_vector(item, as_of) for key, item in resolved.items()}
    buys = buys.copy()
    buys["minimum"] = buys.condition_id.map(mins)
    settlements = {}
    for row in buys.drop_duplicates(["condition_id", "token_id"]).itertuples(index=False):
        vector = official.get(row.condition_id)
        if vector is not None and len(vector) != 2:
            raise ValueError("Opposite-outcome replay requires binary payouts")
        if vector is not None:
            settlements[row.condition_id, row.token_id] = (
                settlement_clock(resolved[row.condition_id]["resolved_at"]),
                1 - vector[int(row.outcome_index)],
            )
    rows = []
    for band, sample in [
        (f"below_{high_cutoff * 100:g}c", buys),
        (f"{low_cutoff * 100:g}_to_{high_cutoff * 100:g}c", buys.loc[buys.price.ge(low_cutoff)]),
    ]:
        for scale in scales:
            for scenario, use_mins, cap, batch in [
                ("fractional", False, None, False),
                ("order_minimum", True, None, False),
                ("cash_limited", True, args.bankroll, False),
                ("accumulate", True, None, True),
                ("accumulate_cash_limited", True, args.bankroll, True),
            ]:
                rows.append(
                    {
                        "band": band,
                        "copy_pct": 100 * scale,
                        "scenario": scenario,
                        **simulate(
                            sample,
                            settlements,
                            scale,
                            minimums=use_mins,
                            bankroll=cap,
                            accumulate=batch,
                        ),
                    }
                )
    result = pd.DataFrame(rows)
    args.output.mkdir(parents=True)
    result.to_csv(args.output / "summary.csv", index=False)
    settlement_rows = pd.DataFrame(
        [
            (condition, token, timestamp, payout)
            for (condition, token), (timestamp, payout) in settlements.items()
        ],
        columns=["condition_id", "token_id", "settlement_timestamp", "inverse_payout"],
    )
    buys[["condition_id", "token_id", "timestamp", "size", "price", "minimum"]].merge(
        settlement_rows, on=["condition_id", "token_id"], how="left", validate="many_to_one"
    ).to_parquet(args.output / "inputs.parquet", index=False)
    (args.output / "run.json").write_text(
        json.dumps(
            {
                "wallet_report": str(args.report),
                "first_entry_date": meta["first_entry_date"],
                "last_entry_before": meta["today"],
                "as_of": meta["as_of"],
                "bankroll": args.bankroll,
                "min_sizes": sorted(set(mins.values())),
                "opening_fee": OPENING_FEE,
            },
            indent=2,
        )
        + "\n"
    )
    cols = [
        "band",
        "copy_pct",
        "scenario",
        "copied_fills",
        "markets",
        "max_per_market",
        "starting_cash_needed",
        "net_pnl",
    ]
    print(result[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
