"""Replay position sizing on frozen 15-minute settlement and subsecond trades."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from .directional_entries import delayed
from .passive_settlement import tick_inputs
from .settlement_replay import FEE, replay
from .subsecond_scalp import REPRICE, prepare, reprice

ARTIFACTS = Path("backend/research/artifacts")
RECORDER = Path("backend/data/recorder/parquet")
PI = Path("backend/data/pi_kaggle_refresh_20261119")
SETTLEMENT_POLICIES = ("spot_only", "spot_and_book")


def venue_settlement(config, root, book_root):
    panel = tick_inputs(root, book_root)
    panel = panel.loc[panel.decision_ms.gt(panel.known_ms)].copy()
    for policy in SETTLEMENT_POLICIES:
        panel[policy] = np.nan
        for checkpoint, rows in panel.groupby("minutes_left"):
            coefficients = pd.Series(config["model_coefficients"][f"{checkpoint}_{policy}"])
            panel.loc[rows.index, policy] = expit(
                rows[coefficients.index].to_numpy() @ coefficients
            )
        entries = replay(panel, policy, delayed=False, recorded=True)
        priced = delayed(entries.assign(yes=entries.buy_yes, win=entries.payout), book_root)
        yield priced.assign(fill_price=priced.entry, net_pnl=priced.pnl)


def settlement_inputs(artifacts):
    root = artifacts / "settlement_replay_100ms"
    d = pd.read_parquet(root / "decisions.parquet")
    historical = d.loc[d.source.eq("historical") & d.policy.isin(SETTLEMENT_POLICIES)].copy()
    historical["period"] = np.where(
        historical.open_ms < pd.Timestamp("2026-08-01T00:00Z").value // 1_000_000,
        "july_reference",
        "aug_sep_history",
    )
    config = json.loads((root / "config.json").read_text())
    pieces = [historical]
    for name, quotes, spot in (
        ("laptop", RECORDER, RECORDER),
        ("pi", PI / "parquet_shock", PI / "parquet_hourly"),
    ):
        for priced in venue_settlement(config, spot, quotes):
            pieces.append(priced.assign(period=name, scenario="100ms_venue"))
    all_rows = pd.concat(pieces, ignore_index=True).dropna(subset=["net_pnl"])
    all_rows["charged_cost"] = all_rows.fill_price + FEE
    all_rows["signal_cost"] = all_rows.limit + FEE
    all_rows["edge_strength"] = all_rows.edge
    all_rows["kelly_score"] = all_rows.edge / (
        all_rows.signal_cost * (1 - all_rows.signal_cost)
    ).clip(lower=0.005)
    all_rows["net_at_limit"] = all_rows.payout - all_rows.signal_cost
    all_rows["strategy"] = all_rows.policy
    all_rows["win"] = all_rows.payout
    return all_rows


def scalp_inputs(artifacts):
    root = artifacts / "subsecond_15m_venue_20261119"
    output = []
    for name, filename, path in (
        ("laptop", "development_orders.parquet", RECORDER),
        ("pi", "evaluation_orders.parquet", PI / "parquet_shock"),
    ):
        t = pd.read_parquet(root / filename)
        t = t.loc[
            t.rule.isin(["spot_jump", REPRICE])
            & t.latency_ms.eq(100)
            & t.hold_ms.eq(750)
            & t.net.notna()
            & t.entry.notna()
        ].copy()
        markets, books, spots, _ = prepare(path)
        expiries = markets.set_index("ticker").close_ms
        for (rule, ticker), rows in t.groupby(["rule", "ticker"]):
            at = rows.decision_ms.to_numpy()
            book = books[ticker]
            spot = spots[rows.asset.iloc[0]]
            ix = book.asof(at - 1, receipt=True)
            if (ix < 0).any():
                raise ValueError("Original scalp signal no longer matches its order book")
            side = rows.side.to_numpy(dtype=int)
            t.loc[rows.index, "signal_cost"] = book.ask[side, ix] + FEE
            if rule == REPRICE:
                mid = (book.ask[0, ix] + book.bid[0, ix]) / 2
                spread = book.ask[0, ix] - book.bid[0, ix]
                move = np.log(spot.price(at - 1) / spot.price(book.recv[ix]))
                sigma = spot.volatility.reindex(((at - 1) // 1000) * 1000).to_numpy()
                change = reprice(mid, move, (expiries[ticker] - at) / 1000, sigma)
                strength = np.abs(change) - spread - 2 * FEE
            else:
                strength = np.abs(spot.impulse(at - 1))
            if not np.isfinite(strength).all() or (strength <= 0).any():
                raise ValueError("Scalp strength reconstruction failed")
            t.loc[rows.index, "edge_strength"] = strength
        output.append(
            t.assign(
                period=name,
                scenario="100ms_venue",
                strategy=t.rule,
                charged_cost=t.entry + FEE,
                net_at_limit=t.net - (t.signal_cost - t.entry - FEE),
                net_pnl=t.net,
                win=t.net.gt(0),
            )
        )
    return pd.concat(output, ignore_index=True)


def size_replay(data, reference_period):
    result = []
    decisions = []
    for strategy, group in data.groupby("strategy"):
        for scenario, rows in group.groupby("scenario"):
            base = rows.loc[rows.period.eq(reference_period)]
            if base.empty:
                base = group.loc[
                    group.period.eq(reference_period) & group.scenario.eq("delayed_limit")
                ]
            models = {
                "flat_shares": np.ones(len(rows)),
                "flat_cash": 1 / rows.signal_cost,
                "signal_weighted": rows.edge_strength,
            }
            if "kelly_score" in rows:
                models["kelly_weighted"] = rows.kelly_score
            factors = {
                "flat_shares": 1,
                "flat_cash": (1 / base.signal_cost).mean(),
                "signal_weighted": base.edge_strength.mean(),
            }
            if "kelly_score" in base:
                factors["kelly_weighted"] = base.kelly_score.mean()
            for sizing, raw in models.items():
                weighted = rows.assign(
                    multiplier=np.clip(raw / factors[sizing], 0.25, 3), sizing=sizing
                )
                decisions.append(weighted)
                for period, sample in weighted.groupby("period"):
                    norm = (
                        sample.charged_cost.sum() / (sample.charged_cost * sample.multiplier).sum()
                    )
                    pnl = sample.net_pnl * sample.multiplier
                    at_limit = (sample.net_at_limit * sample.multiplier).sum()
                    at_limit *= (
                        sample.signal_cost.sum() / (sample.signal_cost * sample.multiplier).sum()
                    )
                    result.append(
                        {
                            "strategy": strategy,
                            "period": period,
                            "scenario": scenario,
                            "sizing": sizing,
                            "fills": len(sample),
                            "win_rate": sample.win.mean(),
                            "equal_spend_pnl": pnl.sum() * norm,
                            "equal_spend_pnl_at_limit": at_limit,
                            "cost": sample.charged_cost.sum(),
                            "size_pnl_correlation": sample.multiplier.corr(sample.net_pnl)
                            if sample.multiplier.nunique() > 1
                            else np.nan,
                        }
                    )
    return pd.DataFrame(result), pd.concat(decisions, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", default=ARTIFACTS, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    results = []
    decisions = []
    for frames, reference in [
        (settlement_inputs(args.artifacts), "july_reference"),
        (scalp_inputs(args.artifacts), "laptop"),
    ]:
        summary, tape = size_replay(frames, reference)
        results.append(summary)
        decisions.append(tape)
    args.output.mkdir(parents=True)
    result = pd.concat(results, ignore_index=True)
    result.to_csv(args.output / "summary.csv", index=False)
    pd.concat(decisions, ignore_index=True).to_parquet(
        args.output / "decisions.parquet", index=False
    )
    pivot = result.pivot(
        index=["strategy", "period", "scenario", "fills", "win_rate"],
        columns="sizing",
        values="equal_spend_pnl",
    )
    print(pivot.round(4).to_string())


if __name__ == "__main__":
    main()
