"""Replay frozen minute decisions on subsecond recorded Webull quotes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from backend.trading.audit_pricer import quoted_edge
from backend.trading.data.minute import WINDOW
from backend.trading.data.tick_capture import MINUTE_MS, book_rows, minute_source
from backend.trading.env.kalshi_15m_env import DOLLAR, FEE, ExecutionConfig, MarketTape
from backend.trading.features.panel import build_panel
from backend.trading.models.pricer import forecast, load_pricer

DELAYS = (100, 250, 500, 1_000, 60_000)
SIDES = ("yes", "no")


def btc_signals(panel, model, cutoff, device):
    tape = MarketTape(panel, ExecutionConfig())
    rows = panel.minutes(panel.starts)
    rows = rows[panel.tau(rows) > 1]
    rows = rows[tape.session_open[rows] & tape.session_open[rows + 1]]
    if not len(rows):
        raise ValueError("No synchronized capture rows fall inside the replay session")
    p, _, _ = forecast(model, panel, rows, device)
    edges, sides = quoted_edge(tape, rows, p)
    selected = edges[:, 0] > max(0, cutoff)
    rows = rows[selected]
    side = sides[selected, 0]
    outcome = panel.labels(rows)[:, 0]
    tickers = [tape.tickers[row - WINDOW + int(panel.tau(row))][0] for row in rows]
    timestamp = panel.timestamps[rows] * 1_000
    result = pd.DataFrame(
        {
            "ticker": tickers,
            "decision_ms": timestamp,
            "close_ms": (timestamp // (WINDOW * MINUTE_MS) + 1) * WINDOW * MINUTE_MS,
            "side": side,
            "decision_ask_ticks": tape.quotes[rows, 0, 2 * side + 1],
            "expected_net_edge": edges[selected, 0],
            "probability_yes": p[selected, 0],
            "payout_ticks": np.where(side == 0, outcome, 1 - outcome).astype(int) * DOLLAR,
        }
    )
    return result, int(np.isfinite(edges[:, 0]).sum())


def replay_orders(signals, books, delays, max_age):
    """Keep side and decision fixed and use the executable quote at each arrival."""
    parts = []
    for ticker, signals_for_market in signals.groupby("ticker", sort=False):
        book = books[ticker]
        for delay in delays:
            result = signals_for_market.copy()
            result["latency_ms"] = delay
            result["arrival_ms"] = result.decision_ms + delay
            result["venue_quote_ms"] = np.nan
            price = np.full(len(result), np.nan)
            reason = np.full(len(result), "missing_or_stale_book", dtype=object)
            indices = book_rows(book, result.arrival_ms.to_numpy(), "ts", max_age)
            located = (indices >= 0) & result.arrival_ms.lt(result.close_ms).to_numpy()
            quotes = book.iloc[indices[located]]
            located_price = quotes[list(SIDES)].to_numpy()
            located_side = result.side.to_numpy()[located]
            current_quote = located_price[np.arange(len(quotes)), located_side]
            price[located] = np.rint(current_quote * DOLLAR)
            result.loc[located, "venue_quote_ms"] = quotes.ts.to_numpy()
            reason[located] = np.where(np.isfinite(current_quote), "filled", "no_executable_ask")
            reason[result.arrival_ms.ge(result.close_ms)] = "expired"
            result["status"] = reason
            result["fill_ask_ticks"] = price
            result["net_ticks"] = np.where(
                np.isfinite(price), result.payout_ticks - price - FEE, 0
            ).astype(int)
            parts.append(result)
    if not parts:
        return pd.DataFrame(
            columns=[
                *signals.columns,
                "latency_ms",
                "arrival_ms",
                "venue_quote_ms",
                "status",
                "fill_ask_ticks",
                "net_ticks",
            ]
        )
    return pd.concat(parts, ignore_index=True)


def latency_summary(orders, delays):
    filled = orders.loc[orders.status.eq("filled")]
    common = filled.groupby("decision_ms").latency_ms.nunique()
    common = common.index[common.eq(len(delays))]
    records = []
    for delay in delays:
        group = orders.loc[orders.latency_ms.eq(delay)]
        fills = group.loc[group.status.eq("filled")]
        paired = fills.loc[fills.decision_ms.isin(common)]
        records.append(
            {
                "latency_ms": delay,
                "signals": len(group),
                "fills": len(fills),
                "fill_rate": len(fills) / len(group) if len(group) else np.nan,
                "filled_contract_windows": fills.ticker.nunique(),
                "mean_slippage_cents": (fills.fill_ask_ticks - fills.decision_ask_ticks).mean()
                / 100,
                "net_pnl_dollars": group.net_ticks.sum() / DOLLAR,
                "net_cents_per_signal": group.net_ticks.mean() / 100,
                "net_cents_per_fill": fills.net_ticks.mean() / 100,
                "common_fills": len(paired),
                "common_mean_ask_cents": paired.fill_ask_ticks.mean() / 100,
                "common_net_cents_per_fill": paired.net_ticks.mean() / 100,
            }
        )
    return pd.DataFrame(records)


def run(args):
    torch.set_num_threads(args.workers)
    device = torch.device("cpu")
    cutoffs = pd.read_csv(args.cutoffs)
    cutoff = float(cutoffs.loc[cutoffs.asset.eq("BTC"), "net_edge_cutoff"].item())
    if not np.isfinite(cutoff):
        raise ValueError("Expected a finite validation cutoff for BTC")
    source, books = minute_source(
        args.capture, args.metadata, args.quotes, args.coinbase_bars, args.max_age_ms, args.workers
    )
    panel = build_panel(source)
    model, state = load_pricer(args.pricer, panel, device)
    if state.get("pricer_mode") != "residual":
        raise ValueError("Expected a frozen residual-pricer checkpoint")
    signals, eligible = btc_signals(panel, model, cutoff, device)
    orders = replay_orders(signals, books, DELAYS, args.max_age_ms)
    summary = latency_summary(orders, DELAYS)

    args.output.mkdir(parents=True, exist_ok=True)
    signals.to_csv(args.output / "signals.csv", index=False)
    orders.to_csv(args.output / "orders.csv", index=False)
    summary.to_csv(args.output / "latency.csv", index=False)
    metadata = {
        "capture": str(args.capture),
        "pricer": str(args.pricer),
        "validation_cutoffs": str(args.cutoffs),
        "btc_cutoff": cutoff,
        "max_quote_age_ms": args.max_age_ms,
        "eligible_btc_decisions": eligible,
        "synchronized_windows": len(panel.starts),
        "signal_windows": signals.ticker.nunique(),
        "first_signal_utc": str(pd.to_datetime(signals.decision_ms.min(), unit="ms", utc=True)),
        "last_signal_utc": str(pd.to_datetime(signals.decision_ms.max(), unit="ms", utc=True)),
    }
    (args.output / "replay.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(summary.to_string(index=False), flush=True)
    print(json.dumps(metadata, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "metadata", "quotes", "coinbase-bars", "pricer", "cutoffs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--max-age-ms", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.max_age_ms, args.workers) < 1:
        parser.error("Use a positive quote age and worker count")
    run(args)


if __name__ == "__main__":
    main()
