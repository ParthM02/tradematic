"""Select a 15-minute spot-following regime before June and test an opening dislocation rule."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from .passive_settlement import AUGUST, FIT_END, TEST_START, tick_inputs
from .settlement_replay import CHECKPOINTS, FEE, MAX_SPREAD, TICK_DELAY, history_panel
from .strike_pairs import load_books, tick_matrix

GROUP = ["minutes_left", "distance_band", "price_band"]


def states(panel):
    rows = panel.loc[
        panel.spread.le(MAX_SPREAD + 1e-9) & panel.spot_z.notna() & panel.midpoint.notna()
    ].copy()
    if "known_ms" in rows:
        rows = rows.loc[rows.known_ms.lt(rows.decision_ms)]
    opening = rows.minutes_left.eq(14)
    # At the first completed minute, consider both sides near the published window's start.
    # The pre-open Coinbase average is a proxy for that starting value.
    p = ndtr(rows.spot_z)
    yes_edge, no_edge = p - rows.yes_ask, 1 - p - rows.no_ask
    rows["yes"] = np.where(opening, yes_edge.ge(no_edge), rows.spot_z.ge(0))
    rows["limit"] = np.where(rows.yes, rows.yes_ask, rows.no_ask).round(6)
    rows["distance_band"] = np.where(rows.spot_z.abs().ge(2), "2+", "1-2")
    rows["price_band"] = pd.cut(rows.limit, bins=[0.2, 0.5, 0.7, 0.85, 0.97], right=False)
    rows["win"] = np.where(
        rows.yes, rows.result.map({"yes": 1.0, "no": 0.0}), rows.result.map({"yes": 0.0, "no": 1.0})
    )
    return rows.loc[
        (opening & rows.spot_z.abs().le(0.25) & np.maximum(yes_edge, no_edge).ge(0.08 - 1e-9))
        | (~opening & rows.spot_z.abs().ge(1) & rows.price_band.notna())
    ].copy()


def statistics(rows):
    days = pd.to_datetime(rows.decision_ms, unit="ms", utc=True).dt.floor("D")
    totals = rows.groupby(days).pnl.agg(["sum", "count"])
    n = totals["count"].sum()
    net = totals["sum"].sum()
    low = np.nan
    if n:
        totals = totals.reindex(pd.date_range(days.min(), days.max()), fill_value=0)
        weeks = totals.groupby(np.arange(len(totals)) // 7).sum()
        if len(weeks) > 1:
            err = (
                np.sqrt(
                    np.square(weeks["sum"] - net / n * weeks["count"]).sum()
                    * len(weeks)
                    / (len(weeks) - 1)
                )
                / n
            )
            low = net / n - 1.96 * err
    return {
        "signals": len(rows),
        "filled": int(rows.fill.sum()),
        "scored": int(n),
        "net": net,
        "per_scored": net / n if n else np.nan,
        "lower_week_cluster": low,
    }


def delayed(rows, book_dir=None, next_packet=False):
    rows = rows.copy()
    if book_dir is None:
        px = np.where(rows.yes, rows.yes_ask_delayed, rows.no_ask_delayed)
    elif rows.empty:
        px = np.array([])
    else:
        books = load_books([book_dir], rows.ticker)
        grouped = dict(tuple(books.groupby("ticker")))
        px = []
        for r in rows.itertuples():
            active = pd.DataFrame(
                [
                    {
                        "ticker": r.ticker,
                        "known": r.known_ms,
                        "open_ms": r.open_ms,
                        "close_ms": r.close_ms,
                    }
                ]
            )
            yes, no = tick_matrix(
                active,
                grouped,
                np.array([r.decision_ms + TICK_DELAY]),
                "ts",
                next_packet=next_packet,
            )
            px.append((yes if r.yes else no).item())
        px = np.array(px)
    rows["fill"] = np.isfinite(px) & (px <= rows.limit + 1e-9)
    rows["entry"] = np.where(rows.fill, px, np.nan)
    rows["pnl"] = rows.win - rows.entry - FEE
    return rows


def apply_rules(rows, best):
    match = (
        rows.minutes_left.eq(best.minutes_left)
        & rows.distance_band.eq(best.distance_band)
        & rows.price_band.eq(best.price_band)
    )
    chosen = rows.loc[match | rows.minutes_left.eq(14)].copy()
    chosen["rule"] = np.where(chosen.minutes_left.eq(14), "opening_dislocation", "spot_following")
    return chosen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history", type=Path, action="append", required=True)
    p.add_argument("--recording", type=Path, action="append", default=[])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("select a new output directory")
    horizons = (14, *CHECKPOINTS)
    rows = delayed(states(history_panel(args.history, horizons)))
    train = rows.loc[rows.close_ms.lt(FIT_END) & rows.minutes_left.ne(14)]
    scores = pd.DataFrame(
        [
            dict(zip(GROUP, key, strict=True)) | statistics(g)
            for key, g in train.groupby(GROUP, observed=True)
        ]
    )
    qualified = scores.loc[scores.scored.ge(100)].dropna(subset=["lower_week_cluster"])
    if qualified.empty:
        p.error("no training cell reaches the 100-settlement minimum")
    best = qualified.sort_values("lower_week_cluster", ascending=False).iloc[0]
    candles = apply_rules(rows, best)
    candles["period"] = np.select(
        [
            candles.close_ms.lt(FIT_END),
            candles.decision_ms.lt(TEST_START),
            candles.decision_ms.lt(AUGUST),
        ],
        ["fit", "June", "July to August 14"],
        default="August 15 onward",
    )
    parts = [candles.assign(execution="next_minute")]
    for root in args.recording:
        book = root.with_name("parquet_shock") if root.name == "parquet_hourly" else root
        candidates = apply_rules(states(tick_inputs(root, book, horizons)), best)
        for execution, next_packet in [("100ms", False), ("next_update_after_100ms", True)]:
            parts.append(
                delayed(candidates, book, next_packet).assign(
                    period=root.parent.name, execution=execution
                )
            )
    actions = pd.concat(parts, ignore_index=True)
    metrics = pd.DataFrame(
        [
            dict(zip(["rule", "period", "execution"], key, strict=True)) | statistics(g)
            for key, g in actions.groupby(["rule", "period", "execution"])
        ]
    )
    args.output.mkdir(parents=True)
    actions.assign(price_band=actions.price_band.astype(str)).to_parquet(
        args.output / "decisions.parquet", index=False
    )
    scores.to_csv(args.output / "selection.csv", index=False)
    metrics.to_csv(args.output / "results.csv", index=False)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
