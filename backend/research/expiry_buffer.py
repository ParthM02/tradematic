"""Replay directional entries on large projected final-average-to-strike distances."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .last_minute_replay import second_mids
from .settlement_replay import ASSETS, FEE, MINUTE, TICK_DELAY
from .strike_pairs import recorded, tick_matrix

SECONDS_LEFT = np.arange(45, 4, -1)
BUFFER = 3.0
MAX_PRICE = 0.90
BASIS_FLOOR = 0.0002


def known_basis(anchors, clocks):
    """Use up to eight recent published 15m starting strikes for each clock."""
    ratio = np.full(len(clocks), np.nan)
    noise = ratio.copy()
    for i, clock in enumerate(clocks):
        prior = anchors.loc[
            anchors.known.le(clock)
            & anchors.open_ms.le(clock)
            & anchors.open_ms.gt(clock - 2 * 60 * MINUTE)
        ].tail(8)
        if len(prior) < 2 or clock - prior.open_ms.iloc[-1] > 30 * MINUTE:
            continue
        ratio[i] = prior.log_basis.tail(3).median()
        noise[i] = max(
            BASIS_FLOOR, 1.4826 * (prior.log_basis - prior.log_basis.median()).abs().median()
        )
    return ratio, noise


def projected_distance(clocks, close, mids, vol, basis, basis_sd, strikes):
    remaining = (close - clocks) // 1000
    observed = mids.reindex(np.arange(close - 59_000, clocks[-1] + 1, 1000))
    now = mids.reindex(clocks).to_numpy()
    # Cumulative sum propagates a missing second to subsequent projections.
    accumulated = np.cumsum(observed.to_numpy())[60 - remaining - 1]
    projection = (accumulated + remaining * now) / 60
    mu = projection * np.exp(basis)
    w = remaining * (remaining + 1) * (2 * remaining + 1) / (6 * 60**2)
    sigma = np.hypot(
        vol.reindex(clocks).to_numpy() * now * np.exp(basis) * np.sqrt(w), mu * basis_sd
    )
    return (mu[:, None] - strikes[None, :]) / sigma[:, None]


def replay(root, asset):
    slim = root.name == "parquet_hourly"
    alt = root.with_name("parquet_shock") if slim else root
    m, books = recorded(root, [alt] if slim else [], asset, hourly_expiries_only=False)
    data = pd.read_parquet(
        alt / "cb_ticker.parquet",
        columns=["product", "ts", "recv", "bid", "ask"],
        filters=[("product", "=", f"{asset}-USD")],
    )
    mids = second_mids(data, max_age_ms=5000)
    vol = np.sqrt(np.log(mids).diff().pow(2).rolling(300, min_periods=180).mean())
    average = mids.rolling(60).mean()
    anchors = m.loc[(m.close_ms - m.open_ms).eq(15 * MINUTE)].sort_values("open_ms").copy()
    anchors["log_basis"] = np.log(anchors.strike / average.reindex(anchors.open_ms).to_numpy())
    anchors = anchors.dropna(subset=["log_basis"])
    book = dict(tuple(books.groupby("ticker", sort=False)))
    trades, coverage = [], []
    for close, mkt in m.groupby("close_ms"):
        mkt = mkt.sort_values("ticker").reset_index(drop=True)
        clocks = close - SECONDS_LEFT * 1000
        basis, noise = known_basis(anchors, clocks)
        z = projected_distance(clocks, close, mids, vol, basis, noise, mkt.strike.to_numpy())
        yes, no = tick_matrix(mkt, book, clocks, "recv")
        px = np.where(z >= 0, yes, no)
        ready = np.isfinite(z) & np.isfinite(px)
        eligible = ready & (np.abs(z) >= BUFFER) & (px <= MAX_PRICE + 1e-9)
        coverage.append(
            {
                "source": root.parent.name,
                "asset": asset,
                "close_ms": close,
                "listed": len(mkt),
                "ready_strikes": int(ready.any(axis=0).sum()),
            }
        )
        times = np.flatnonzero(eligible.any(axis=1))
        if not len(times):
            continue
        i = times[0]
        j = np.where(eligible[i], px[i], np.inf).argmin()
        side = "yes" if z[i, j] >= 0 else "no"
        mrow = mkt.iloc[j]
        when = clocks[i]
        for scenario, delay, after in (
            ("100ms", TICK_DELAY, False),
            ("next_update_after_100ms", TICK_DELAY, True),
        ):
            y, n = tick_matrix(
                mkt.iloc[[j]], book, np.array([when + delay]), "ts", next_packet=after
            )
            entry = (y if side == "yes" else n)[0, 0]
            fill = bool(np.isfinite(entry) and entry <= px[i, j] + 1e-9)
            pnl = (
                float(mrow.result == side) - entry - FEE
                if fill and mrow.result in ("yes", "no")
                else np.nan
            )
            trades.append(
                {
                    "source": root.parent.name,
                    "asset": asset,
                    "close_ms": close,
                    "decision_ms": when,
                    "ticker": mrow.ticker,
                    "side": side,
                    "seconds_left": SECONDS_LEFT[i],
                    "z": z[i, j],
                    "log_basis": basis[i],
                    "basis_sd": noise[i],
                    "limit": px[i, j],
                    "scenario": scenario,
                    "fill": fill,
                    "entry": entry if fill else np.nan,
                    "result": mrow.result,
                    "net_pnl": pnl,
                }
            )
    return trades, coverage


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recording", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("select a new output directory")
    trades, coverage = [], []
    for root in args.recording:
        for a in ASSETS:
            t, c = replay(root, a)
            trades.extend(t)
            coverage.extend(c)
    out = pd.DataFrame(
        trades,
        columns=[
            "source",
            "asset",
            "close_ms",
            "decision_ms",
            "ticker",
            "side",
            "seconds_left",
            "z",
            "log_basis",
            "basis_sd",
            "limit",
            "scenario",
            "fill",
            "entry",
            "result",
            "net_pnl",
        ],
    )
    args.output.mkdir(parents=True)
    out.to_csv(args.output / "decisions.csv", index=False)
    pd.DataFrame(coverage).to_csv(args.output / "coverage.csv", index=False)
    if len(out):
        print(
            out.groupby(["source", "scenario"])
            .net_pnl.agg(["size", "count", "sum", "mean"])
            .to_string()
        )


if __name__ == "__main__":
    main()
