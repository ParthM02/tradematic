"""Train a settlement pricer, early-stop chronologically, and audit calibration."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from backend.trading.calibration import calibration_report
from backend.trading.data.minute import LOOKBACK, time_bucket
from backend.trading.env.kalshi_15m_env import DOLLAR, FEE
from backend.trading.features.panel import Panel, chronological_splits
from backend.trading.models.pricer import (
    PricingEnsemble,
    fit_pricer_calibration,
    forecast,
    market_anchor_columns,
    pricing_loss,
)


def panel_id(panel):
    signature = hashlib.sha256()
    for data in (
        panel.timestamps,
        panel.starts,
        panel.outcomes,
        panel.features,
        panel.quotes,
        panel.last_price,
        panel.volume,
        panel.tickers,
    ):
        signature.update(memoryview(np.ascontiguousarray(data)).cast("B"))
    return signature.hexdigest()


def train(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    panel = Panel.load(args.panel)
    splits = chronological_splits(panel)
    minutes = {split: panel.minutes(starts) for split, starts in splits.items()}
    train_rows = minutes["train"]
    # Include exactly the history each training sample can see.
    features = panel.features[train_rows[0] - LOOKBACK + 1 : train_rows[-1] + 1]
    center, scale = features.mean(axis=0), features.std(axis=0).clip(min=1e-7)
    torch.manual_seed(args.seed)
    residual = args.mode == "residual"
    columns = market_anchor_columns(panel.names) if residual else None
    ensemble = PricingEnsemble(
        len(panel.names), args.hidden, args.members, anchor_columns=columns
    ).to(device)
    rng = np.random.default_rng(args.seed)
    sample_weight = None
    if residual:
        fee = FEE / DOLLAR
        half_spread = (panel.quotes[:, :, 1] - panel.quotes[:, :, 0]) / 2
        # Use the observable cost to move from midpoint to ask and hold to settlement.
        sample_weight = np.where(np.isfinite(half_spread), fee / (fee + half_spread), 0.25)

    def batch(model, rows, regularize=False):
        history = torch.from_numpy(panel.inputs(rows)).to(device)
        y = torch.as_tensor(panel.labels(rows), device=device, dtype=torch.float32)
        buckets = torch.from_numpy(time_bucket(panel.tau(rows))).to(device)
        logits = model(history)[1]
        weights = (
            None
            if sample_weight is None
            else torch.as_tensor(sample_weight[rows], dtype=torch.float32, device=device)
        )
        loss = pricing_loss(logits, y, buckets, weights)
        if residual and regularize:
            correction = logits - model.offset(history[:, -1])
            loss = loss + args.residual_penalty * correction.square().mean()
        return loss

    for i, model in enumerate(ensemble.members):
        model.center.copy_(torch.from_numpy(center))
        model.scale.copy_(torch.from_numpy(scale))
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        best, best_state, stale = float("inf"), None, 0
        for epoch in range(args.epochs):
            model.train()
            shuffled = rng.permutation(train_rows)
            if args.train_minutes is not None:
                shuffled = shuffled[: args.train_minutes]
            for offset in range(0, len(shuffled), args.batch_size):
                loss = batch(model, shuffled[offset : offset + args.batch_size], regularize=True)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            model.eval()
            with torch.inference_mode():
                scores = [
                    batch(model, rows).item() * len(rows)
                    for rows in np.array_split(
                        minutes["selection"],
                        int(np.ceil(len(minutes["selection"]) / args.batch_size)),
                    )
                ]
            score = sum(scores) / len(minutes["selection"])
            print(
                f"Member {i + 1}, epoch {epoch + 1}, selection BCE + Brier {score:.5f}", flush=True
            )
            if score < best:
                best, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
            else:
                stale += 1
                if stale >= args.patience:
                    break
        model.load_state_dict(best_state)

    save_and_audit(
        ensemble, panel, splits, args.output, args.hidden, args.members, args.batch_size, device
    )


def save_and_audit(ensemble, panel, splits, output, hidden, members, batch_size, device):
    rows = panel.minutes(splits["calibration"])
    fit_pricer_calibration(ensemble, panel, rows, device, batch_size)
    rows = panel.minutes(splits["validation"])
    p, _, raw = forecast(ensemble, panel, rows, device, batch_size)
    quotes = panel.quotes[rows, :, :2].mean(axis=-1)
    report = calibration_report(
        {"Neural calibrated": p, "Neural raw": raw, "Kalshi mid": quotes},
        panel.labels(rows),
        panel.tau(rows),
        output / "validation",
        comparison_mask=np.isfinite(quotes),
    )
    print(report[report.tau_bucket.eq("all")].to_string(index=False), flush=True)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": ensemble.state_dict(),
            "features": list(panel.names),
            "hidden": hidden,
            "members": members,
            "pricer_mode": "residual"
            if ensemble.members[0].anchor_columns is not None
            else "direct",
            "panel_id": panel_id(panel),
        },
        output / "pricer.pt",
    )
    boundaries = {
        name: {
            "windows": len(windows),
            "first_window_utc": pd.Timestamp(
                panel.timestamps[windows[0]], unit="s", tz="UTC"
            ).isoformat(),
            "last_window_utc": pd.Timestamp(
                panel.timestamps[windows[-1]], unit="s", tz="UTC"
            ).isoformat(),
        }
        for name, windows in splits.items()
    }
    (output / "splits.json").write_text(json.dumps(boundaries, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=("residual", "direct"), default="residual")
    parser.add_argument("--residual-penalty", type=float, default=0.02)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--train-minutes", type=int, help="Cap sampled minutes per member and epoch"
    )
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--members", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    if not np.isfinite(args.residual_penalty) or args.residual_penalty < 0:
        parser.error("Residual penalty must be finite and nonnegative")
    if min(args.epochs, args.patience, args.batch_size, args.threads) < 1 or args.members < 2:
        parser.error("Use positive training counts and at least two ensemble members")
    if (
        args.hidden < 4
        or args.hidden % 4
        or (args.train_minutes is not None and args.train_minutes < 1)
    ):
        parser.error(
            "Use a positive hidden width divisible by four and a positive train-minutes cap"
        )
    train(args)


if __name__ == "__main__":
    main()
