"""Price one co-expiring digital from the other market's quote and recent Coinbase volatility."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from .settlement_replay import (
    ASSETS,
    FEE,
    MAX_SPREAD,
    MIN_EDGE,
    MINUTE,
    TICK_DELAY,
    tick_bars,
    utc_ms,
)
from .strike_pairs import SIDES, history, recorded, tick_matrix

MINUTES_LEFT = (10, 5, 2)


def volatility(bars):
    bars = bars.reindex(np.arange(bars.index.min(), bars.index.max() + MINUTE, MINUTE))
    sq = np.log(bars.close.where(bars.close.gt(0))).diff().pow(2)
    rms = np.sqrt(
        (sq.rolling(15, min_periods=12).mean() + sq.rolling(60, min_periods=45).mean()) / 2
    )
    return rms.where(bars.close.notna() & rms.gt(0))


def probability_bounds(yes, no, shift):
    """Conservative bounds from the reference bid/ask and 0.75x to 1.50x return scale."""
    zlo, zhi = ndtri(1 - no), ndtri(yes)
    a, b = shift / 0.75, shift / 1.50
    return ndtr(zlo + np.minimum(a, b)), ndtr(zhi + np.maximum(a, b))


def select(m, yes, no, scales, policy):
    strikes = m.strike.to_numpy()
    short = (m.close_ms - m.open_ms).eq(15 * MINUTE).to_numpy()
    decent = (
        np.isfinite(yes)
        & np.isfinite(no)
        & (yes + no - 1 <= MAX_SPREAD + 1e-9)
        & (yes + no >= 1 - 1e-9)
    )
    for i, scale in enumerate(scales):
        if not np.isfinite(scale) or scale <= 0:
            continue
        # A reference near either probability endpoint has poorly identified implied location.
        mid = (yes[i] + 1 - no[i]) / 2
        target_short = policy == "buy_15m"
        references = np.flatnonzero(
            decent[i] & (short != target_short) & (mid >= 0.1) & (mid <= 0.9)
        )
        targets = np.flatnonzero(decent[i] & (short == target_short))
        best = None
        for j in targets:
            if not len(references):
                continue
            ref = references[np.abs(strikes[references] - strikes[j]).argmin()]
            shift = np.log(strikes[ref] / strikes[j]) / scale
            if abs(shift) > 2:
                continue
            lo, hi = probability_bounds(yes[i, ref], no[i, ref], shift)
            gains = (lo - yes[i, j] - FEE, 1 - hi - no[i, j] - FEE)
            side = int(np.argmax(gains))
            edge = gains[side]
            if edge >= MIN_EDGE - 1e-9 and (best is None or edge > best[-1]):
                best = (i, j, ref, side, edge)
        if best is not None:
            return best
    return None


def replay(m, q, vol, source, ticks):
    out = []
    groups = dict(tuple(q.groupby("ticker" if ticks else "close_ms", sort=False)))
    for (asset, close), ladder in m.groupby(["asset", "close_ms"]):
        if ladder.open_ms.nunique() < 2:
            continue
        mkt = ladder.sort_values(["strike", "ticker"]).reset_index(drop=True)
        clocks = close - np.array(MINUTES_LEFT) * MINUTE
        scale = vol.reindex(clocks - MINUTE).to_numpy() * np.sqrt(np.array(MINUTES_LEFT) - 2 / 3)
        if ticks:
            yes, no = tick_matrix(mkt, groups, clocks, "recv")
        else:
            panel = groups.get(close)
            if panel is None:
                continue
            pivots = {
                s: panel.pivot(index="clock", columns="ticker", values=s).reindex(
                    columns=mkt.ticker
                )
                for s in SIDES
            }
            yes, no = (pivots[s].reindex(clocks).to_numpy() for s in SIDES)
        for policy in ("buy_hourly", "buy_15m"):
            pick = select(mkt, yes, no, scale, policy)
            if pick is None:
                continue
            i, j, r, direction, edge = pick
            market = mkt.iloc[j]
            side = SIDES[direction]
            limit = (yes, no)[direction][i, j]
            scenarios = {}
            if ticks:
                arrival = clocks[i : i + 1] + TICK_DELAY
                for scenario, after in (("100ms", False), ("next_update_after_100ms", True)):
                    mat = tick_matrix(mkt.iloc[[j]], groups, arrival, "ts", next_packet=after)
                    scenarios[scenario] = mat[direction][0, 0]
            else:
                scenarios["displayed"] = limit
                arr = pivots[side].reindex([clocks[i] + MINUTE])
                scenarios["next_minute"] = arr.iloc[0, j]
            for scenario, px in scenarios.items():
                fill = np.isfinite(px) and px <= limit + 1e-9
                pnl = (
                    float(market.result == side) - px - FEE
                    if fill and market.result in ("yes", "no")
                    else np.nan
                )
                out.append(
                    {
                        "source": source,
                        "policy": policy,
                        "scenario": scenario,
                        "asset": asset,
                        "close_ms": close,
                        "decision_ms": clocks[i],
                        "ticker": market.ticker,
                        "reference": mkt.ticker.iloc[r],
                        "side": side,
                        "limit": limit,
                        "edge": edge,
                        "fill": fill,
                        "entry": px if fill else np.nan,
                        "result": market.result,
                        "net_pnl": pnl,
                    }
                )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history", required=True, type=Path)
    p.add_argument("--recording", type=Path, action="append", default=[])
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("select a new output directory")
    rows = []
    for asset in ASSETS:
        m, q = history(args.history, asset)
        bars = pd.read_csv(
            args.history / "coinbase" / f"{asset.lower()}usd_m1_bars_coinbase.csv",
            usecols=["dt", "close"],
        )
        bars["start"] = utc_ms(bars.dt)
        rows.extend(
            replay(
                m, q, volatility(bars.drop_duplicates("start").set_index("start")), "history", False
            )
        )
        for root in args.recording:
            m, q = recorded(
                root,
                [root.with_name("parquet_shock")] if root.name == "parquet_hourly" else [],
                asset,
            )
            spot = pd.read_parquet(
                root / "cb_ticker.parquet",
                columns=["product", "ts", "recv", "price"],
                filters=[("product", "=", f"{asset}-USD")],
            )
            rows.extend(replay(m, q, volatility(tick_bars(spot)), root.parent.name, True))
    args.output.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(args.output / "decisions.csv", index=False)
    if rows:
        print(
            pd.DataFrame(rows)
            .groupby(["source", "policy", "scenario"])
            .net_pnl.agg(["size", "count", "sum", "mean"])
            .to_string()
        )


if __name__ == "__main__":
    main()
