"""Audit frozen hourly spot-model decisions against Webull venue books and trade prints."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .directional_entries import delayed
from .expiry_flip import trade_tape, trade_through
from .hourly_ladder import frozen_spot_densities, quote_curves, recorded_panel, select_entries
from .settlement_replay import FEE, TICK_DELAY


def print_fills(rows, folder):
    if rows.empty:
        return rows.assign(prints=0, strict_cross_volume=0.0, fill=False, entry=np.nan, pnl=np.nan)
    tape = trade_tape(folder, rows)
    for col in ["time", "yes_price", "no_price", "volume"]:
        tape[col] = pd.to_numeric(tape[col], errors="coerce")
    records = []
    for r in rows.itertuples():
        arrival = r.decision_ms + TICK_DELAY
        n, v = trade_through(
            tape.loc[tape.symbol.eq(r.ticker)],
            "yes" if r.yes else "no",
            arrival,
            min(arrival + 2000, r.close_ms),
            r.limit,
        )
        records.append((n, v))
    rows = rows.copy()
    rows[["prints", "strict_cross_volume"]] = records
    rows["fill"] = rows.strict_cross_volume.ge(1)
    rows["entry"] = rows.limit.where(rows.fill)
    rows["pnl"] = rows.win - rows.entry - FEE
    return rows


def block_interval(rows):
    rng = np.random.default_rng(378)
    totals = np.zeros((5000, 2))
    for _, g in rows.groupby("source"):
        hour = pd.to_datetime(g.decision_ms, unit="ms", utc=True).dt.floor("h")
        table = g.groupby(hour).pnl.agg(["sum", "count"])
        v = table.reindex(
            pd.date_range(table.index.min(), table.index.max(), freq="h"), fill_value=0
        ).to_numpy()
        starts = rng.integers(len(v), size=(len(totals), int(np.ceil(len(v) / 4))))
        idx = ((starts[:, :, None] + np.arange(4)) % len(v)).reshape(len(totals), -1)[:, : len(v)]
        totals += v[idx].sum(axis=1)
    valid = totals[:, 1] > 0
    if not valid.any():
        return np.nan, np.nan
    return np.quantile(totals[valid, 0] / totals[valid, 1], [0.025, 0.975])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--decisions", type=Path, help="previously saved order attempts")
    inputs.add_argument("--model", type=Path, help="hourly ladder config for a new recording")
    p.add_argument("--since", help="only score contracts opened on or after this UTC timestamp")
    p.add_argument("--recording", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("select a new output directory")
    if len({r.parent.name for r in args.recording}) != len(args.recording):
        p.error("duplicate capture names")
    since = pd.to_datetime(args.since, utc=True).value // 1_000_000 if args.since else 0
    if args.decisions:
        saved = pd.read_parquet(args.decisions)
        saved = saved.loc[saved.policy.eq("spot_distribution") & saved.scenario.eq("100ms_limit")]
    else:
        densities = frozen_spot_densities(json.loads(args.model.read_text()))
    rows = []
    seen = set()
    for root in args.recording:
        if args.decisions:
            if not saved.source.eq(root.parent.name).any():
                p.error(f"No saved decisions for {root.parent.name}")
            g = saved.loc[saved.source.eq(root.parent.name) & saved.open_ms.ge(since)].copy()
        else:
            panel = recorded_panel(root)
            panel = panel.loc[panel.open_ms.ge(since)]
            g = select_entries(quote_curves(panel, densities), "spot_distribution")
            g["source"] = root.parent.name
        expiries = list(zip(g.asset, g.close_ms, strict=True))
        if seen.intersection(expiries) or len(set(expiries)) != len(expiries):
            p.error("recordings overlap")
        seen.update(expiries)
        g["yes"] = g.buy_yes
        outcome = g.result.map({"yes": 1.0, "no": 0.0})
        g["win"] = np.where(g.yes, outcome, 1 - outcome)
        for tag, after in (("venue_100ms", False), ("next_venue_update", True)):
            rows.append(delayed(g, root, after).assign(execution=tag))
        rows.append(print_fills(g, root).assign(execution="strict_trade_through_2s"))
    data = pd.concat(rows, ignore_index=True)
    data = data[
        [
            "source",
            "asset",
            "ticker",
            "decision_ms",
            "close_ms",
            "yes",
            "win",
            "limit",
            "execution",
            "fill",
            "entry",
            "pnl",
            "prints",
            "strict_cross_volume",
        ]
    ]
    summaries = []
    for execution, part in data.groupby("execution"):
        lo, hi = block_interval(part)
        for label, group in [("combined", part), *part.groupby("source")]:
            summaries.append(
                {
                    "execution": execution,
                    "source": label,
                    "signals": len(group),
                    "filled": group.fill.sum(),
                    "scored": group.pnl.count(),
                    "net": group.pnl.sum(),
                    "mean_per_scored": group.pnl.mean(),
                    "lower_95": lo if label == "combined" else np.nan,
                    "upper_95": hi if label == "combined" else np.nan,
                }
            )
    args.output.mkdir(parents=True)
    data.to_parquet(args.output / "decisions.parquet", index=False)
    results = pd.DataFrame(
        summaries,
        columns=[
            "execution",
            "source",
            "signals",
            "filled",
            "scored",
            "net",
            "mean_per_scored",
            "lower_95",
            "upper_95",
        ],
    )
    results.to_csv(args.output / "results.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
