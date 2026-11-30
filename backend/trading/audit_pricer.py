"""Compare settlement pricers and audit one-contract entries after fees."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from backend.trading.calibration import calibration_report
from backend.trading.data.minute import ASSETS
from backend.trading.env.kalshi_15m_env import DOLLAR, FEE, ExecutionConfig, MarketTape
from backend.trading.features.panel import Panel, chronological_splits
from backend.trading.models.pricer import forecast, load_pricer
from backend.trading.train_pricer import panel_id


def quoted_edge(tape, rows, probabilities):
    """Choose a side using only the decision quotes and the known session calendar."""
    asks = tape.quotes[rows, :, 1::2]
    sides = np.stack((probabilities, 1 - probabilities), axis=-1)
    open_session = tape.session_open[rows] & tape.session_open[rows + 1]
    admissible = open_session[:, None, None] & (asks > 0) & (asks < DOLLAR)
    edges = np.where(admissible, sides - (asks + FEE) / DOLLAR, -np.inf)
    return edges.max(axis=-1), edges.argmax(axis=-1)


def entry_prices(tape, rows, probabilities):
    edges, side = quoted_edge(tape, rows, probabilities)
    assets = np.arange(len(ASSETS))
    ask_column = 2 * side + 1
    current_ask = tape.quotes[rows[:, None], assets, ask_column]
    next_ask = tape.quotes[rows[:, None] + 1, assets, ask_column]
    fillable = (next_ask > 0) & (next_ask < DOLLAR) & (tape.capacity[rows + 1] >= 1)
    outcome = tape.panel.labels(rows)
    payout = np.where(side == 0, outcome, 1 - outcome).astype(np.int32) * DOLLAR
    return edges, current_ask, next_ask, fillable, payout


def asset_cutoffs(edges):
    return np.array(
        [
            np.quantile(column[np.isfinite(column)], 0.90) if np.isfinite(column).any() else np.inf
            for column in edges.T
        ]
    )


def fee_audit(tape, rows, probabilities, threshold):
    return fee_summary(entry_prices(tape, rows, probabilities), threshold)


def fee_summary(entries, threshold):
    edges, _, fill_price, fillable, payout = entries
    cutoffs = np.broadcast_to(threshold, len(ASSETS))
    selected = edges > cutoffs
    filled = selected & fillable
    net = (payout - fill_price - FEE) / DOLLAR

    records = []
    for i, name in enumerate(("all", *ASSETS), start=-1):
        keep = np.s_[:, :] if i < 0 else np.s_[:, i]
        decisions = np.isfinite(edges[keep]).sum()
        count = filled[keep].sum()
        cashflow = net[keep][filled[keep]]
        quotes = fill_price[keep][filled[keep]]
        records.append(
            {
                "asset": name,
                "net_edge_cutoff": (
                    cutoffs[i] if i >= 0 or np.all(cutoffs == cutoffs[0]) else np.nan
                ),
                "eligible": decisions,
                "selected": selected[keep].sum(),
                "selected_above_fee": (selected[keep] & (edges[keep] > 0)).sum(),
                "filled": count,
                "coverage": selected[keep].sum() / decisions if decisions else np.nan,
                "win_rate": np.mean(cashflow > 0) if count else np.nan,
                "mean_entry_cost": (quotes.mean() + FEE) / DOLLAR if count else np.nan,
                "predicted_gross_at_decision": edges[keep][filled[keep]].mean() + FEE / DOLLAR
                if count
                else np.nan,
                "gross_per_fill": cashflow.mean() + FEE / DOLLAR if count else np.nan,
                "net_per_fill": cashflow.mean() if count else np.nan,
                "net_pnl_one_contract": cashflow.sum(),
                "fees": count * FEE / DOLLAR,
            }
        )
    return records


def brier_delta(probability, midpoint, target, timestamps):
    """Paired UTC-day bootstrap keeps all minutes and assets of each day together."""
    matched = np.isfinite(midpoint)
    delta = np.where(matched, (probability - target) ** 2 - (midpoint - target) ** 2, 0)
    days, day = np.unique(timestamps // 86400, return_inverse=True)
    sums = np.bincount(day, weights=delta.sum(axis=1))
    counts = np.bincount(day, weights=matched.sum(axis=1))
    sums, counts = sums[counts > 0], counts[counts > 0]
    if not len(counts):
        raise ValueError("Paired Brier comparison requires observed quotes")
    picks = np.random.default_rng(24).integers(len(counts), size=(5000, len(counts)))
    lo, hi = np.quantile(sums[picks].sum(axis=1) / counts[picks].sum(axis=1), [0.025, 0.975])
    return {
        "matched_observations": int(counts.sum()),
        "calendar_days": len(days),
        "brier_delta_vs_mid": sums.sum() / counts.sum(),
        "day_bootstrap_ci_low": lo,
        "day_bootstrap_ci_high": hi,
    }


def audit(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    primary = Panel.load(args.panel)
    splits = chronological_splits(primary)
    panel, starts = primary, splits["test"]
    if args.external_panel is not None:
        panel = Panel.load(args.external_panel)
        starts = panel.starts
        if panel.names != primary.names or panel.timestamps[starts[0]] <= primary.timestamps[-1]:
            raise ValueError("External panel must match features and follow the primary panel")
    identity = panel_id(primary)
    config = ExecutionConfig()
    validation_tape = MarketTape(primary, config)
    tape = validation_tape if panel is primary else MarketTape(panel, config)
    rows = panel.minutes(starts)
    tradeable = panel.tau(rows) > 1
    validation = primary.minutes(splits["validation"])
    validation = validation[primary.tau(validation) > 1]
    midpoint = panel.quotes[rows, :, :2].mean(axis=-1)
    targets = panel.labels(rows)
    predictions, fees, per_asset, differences = {"Kalshi mid": midpoint}, [], [], []
    for name, checkpoint in (("Residual pricer", args.pricer), ("Direct pricer", args.reference)):
        if checkpoint is None:
            continue
        model, state = load_pricer(checkpoint, primary, device)
        if state["panel_id"] != identity:
            raise ValueError("Checkpoint must use the primary panel")
        prior, _, _ = forecast(model, primary, validation, device)
        edges, _ = quoted_edge(validation_tape, validation, prior)
        cutoffs = asset_cutoffs(edges)
        probability, _, _ = forecast(model, panel, rows, device)
        predictions[name] = probability
        differences.append(
            {"model": name, **brier_delta(probability, midpoint, targets, panel.timestamps[rows])}
        )
        entries = entry_prices(tape, rows[tradeable], probability[tradeable])
        fees.extend(
            {"model": name, **entry} for entry in fee_summary(entries, np.maximum(0, cutoffs))
        )
        per_asset.extend({"model": name, **entry} for entry in fee_summary(entries, cutoffs))

    calibration_report(
        predictions, targets, panel.tau(rows), args.output, comparison_mask=np.isfinite(midpoint)
    )
    differences = pd.DataFrame(differences)
    fees = pd.DataFrame(fees)
    differences.to_csv(args.output / "paired_brier.csv", index=False)
    fees.to_csv(args.output / "fee_audit.csv", index=False)
    pd.DataFrame(per_asset).to_csv(args.output / "asset_decile_audit.csv", index=False)
    print(differences.to_string(index=False))
    print(fees[fees.asset.eq("all")].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "pricer", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--external-panel", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Set a positive thread count")
    audit(args)


if __name__ == "__main__":
    main()
