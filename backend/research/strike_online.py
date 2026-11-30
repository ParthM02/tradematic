"""Replay a cold-start strike learner that updates when settlements arrive."""

import argparse
import heapq
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from .settlement_replay import FEE

SHARED_STEP = 0.08
COIN_STEP = 0.04
SHARED_DECAY = 0.05
COIN_DECAY = 0.15
EDGE_TIERS = (0.05, 0.10, 0.15, 0.20)
MAX_SIZE = 5
FILL_MODE_WARMUP = 40
NO_ORDER = {
    "order_side": None,
    "estimated_edge": np.nan,
    "limit": np.nan,
    "desired": 0,
    "units": 0,
    "entry_price": np.nan,
    "spend": 0.0,
    "order_won": np.nan,
    "pnl": 0.0,
}
FEATURES = (
    "intercept",
    "market_logit",
    "clearance",
    "time_left",
    "clearance_x_time",
    "settlement_margin",
    "relative_spike",
    "relative_prior_trend",
)


class OnlineStrike:
    def __init__(self, separate=False):
        self.separate = separate
        self.shared = np.zeros(len(FEATURES))
        self.coins = {}
        self.updates = 0

    def predict(self, prior, features, coin):
        local = self.coins.get(coin)
        weights = self.shared if local is None else self.shared + local
        return float(expit(logit(prior) + weights @ features))

    def learn(self, features, coin, predicted, outcome, weight=1.0):
        correction = weight * (outcome - predicted) * features
        coin_step = SHARED_STEP + COIN_STEP if self.separate else COIN_STEP
        if not self.separate:
            self.shared *= 1 - SHARED_STEP * SHARED_DECAY
            self.shared += SHARED_STEP * correction
        local = self.coins.setdefault(coin, np.zeros(len(FEATURES)))
        local *= 1 - coin_step * COIN_DECAY
        local += coin_step * correction
        self.updates += 1

    def state(self):
        return {
            "updates": self.updates,
            "shared": dict(zip(FEATURES, self.shared.tolist(), strict=True)),
            "coins": {
                coin: dict(zip(FEATURES, weights.tolist(), strict=True))
                for coin, weights in self.coins.items()
            },
        }


def feature_vectors(rows, priors):
    clearance = np.log1p(rows.overshoot_bps.clip(lower=0)) - np.log(2)
    time = np.log(rows.seconds_left / 120) / 2
    values = np.column_stack(
        [
            np.ones(len(rows)),
            logit(priors) / 2,
            clearance,
            time,
            clearance * time,
            rows.settlement_margin_in_volatility * 5,
            rows.spike_in_volatility / 3,
            rows.prior_trend_in_volatility / 2,
        ]
    )
    return np.clip(np.where(np.isfinite(values), values, 0.0), -3, 3)


def order(r, p, execution, edge_gate, cap):
    follow_yes = r.side == "yes"
    yes_p = p if follow_yes else 1 - p
    yes_edge, no_edge = yes_p - r.yes_ask - FEE, 1 - yes_p - r.no_ask - FEE
    yes = yes_edge >= no_edge
    edge = yes_edge if yes else no_edge
    if edge < edge_gate - 1e-9:
        return None
    side = "yes" if yes else "no"
    limit = r.yes_ask if yes else r.no_ask
    size = min(cap, 1 + sum(edge >= tier - 1e-9 for tier in EDGE_TIERS))
    entry = getattr(r, f"{execution}_{side}_price")
    units = min(size, int(getattr(r, f"{execution}_{side}_capacity")))
    if units and not (0 < entry <= limit + 1e-9):
        raise ValueError("Executable price exceeds the signal limit")
    won = r.won if yes == follow_yes else 1 - r.won
    cost = (entry + FEE) * units if units else 0.0
    return {
        "order_side": side,
        "estimated_edge": edge,
        "limit": limit,
        "desired": size,
        "units": units,
        "entry_price": entry if units else np.nan,
        "spend": cost,
        "order_won": won,
        "pnl": won * units - cost if units else 0.0,
    }


def miss_multiplier(mode, won, size, probability):
    if won != 0:
        return 1.0
    if mode == "size":
        return float(size)
    if mode == "confidence":
        return 1 + (MAX_SIZE - 1) * max(0.0, 2 * probability - 1)
    return 1.0


def replay(
    frame,
    execution,
    feedback,
    edge_gate=0.02,
    cap=MAX_SIZE,
    *,
    separate=False,
    miss_weighting="none",
):
    if execution not in ("quote", "print") or feedback not in (
        "shadow",
        "fills_after_warmup",
        "orders_and_shadow",
    ):
        raise ValueError("Invalid execution or feedback mode")
    if miss_weighting not in ("none", "size", "confidence") or (
        miss_weighting != "none" and feedback != "orders_and_shadow"
    ):
        raise ValueError("Miss weighting requires order and shadow feedback")
    if not 1 <= cap <= MAX_SIZE:
        raise ValueError("Contract cap is outside the supported range")
    frame = frame.sort_values(["decision_ms", "ticker"], kind="stable").reset_index(drop=True)
    priors = frame.book_same_side.clip(0.005, 0.995).to_numpy()
    x = feature_vectors(frame, priors)
    model = OnlineStrike(separate=separate)
    pending, updates, output = [], [], []
    attempted, recorded, order_feedback = set(), set(), {}

    def advance(clock):
        while pending and pending[0][0] < clock:
            arrived, index, ticker, coin, at_signal, p, y = heapq.heappop(pending)
            snapshot = order_feedback.pop(ticker, None)
            weight = 1.0
            filled_only = feedback == "fills_after_warmup" and model.updates >= FILL_MODE_WARMUP
            if filled_only and snapshot is None:
                continue
            if snapshot is not None and (filled_only or feedback == "orders_and_shadow"):
                index, at_signal, p, y, order_won, size, chosen_p = snapshot
                weight = miss_multiplier(miss_weighting, order_won, size, chosen_p)
            model.learn(x[index], coin, p, y, weight)
            updates.append(
                {
                    "ticker": ticker,
                    "asset": coin,
                    "decision_ms": at_signal,
                    "settlement_recv_ms": arrived,
                    "forecast": p,
                    "outcome": y,
                    "residual": y - p,
                    "update_weight": weight,
                }
            )

    for i, r in enumerate(frame.itertuples(index=False)):
        advance(r.decision_ms)
        p = model.predict(priors[i], x[i], r.asset)
        trade = None if r.ticker in attempted else order(r, p, execution, edge_gate, cap)
        if trade is not None:
            attempted.add(r.ticker)
        if trade is not None and (
            feedback == "orders_and_shadow" or (feedback == "fills_after_warmup" and trade["units"])
        ):
            chosen_p = p if trade["order_side"] == r.side else 1 - p
            order_feedback[r.ticker] = (
                i,
                r.decision_ms,
                p,
                r.won,
                trade["order_won"],
                trade["desired"],
                chosen_p,
            )
        if r.ticker not in recorded and pd.notna(r.settlement_recv_ms) and pd.notna(r.won):
            received = int(r.settlement_recv_ms)
            if received <= r.decision_ms or received < r.close_ms:
                raise ValueError(f"Invalid settlement time for {r.ticker}")
            heapq.heappush(pending, (received, i, r.ticker, r.asset, r.decision_ms, p, r.won))
            recorded.add(r.ticker)
        output.append(
            {
                "ticker": r.ticker,
                "asset": r.asset,
                "decision_ms": r.decision_ms,
                "spike_side": r.side,
                "won": r.won,
                "market_probability": r.book_same_side,
                "online_probability": p,
                "updates_before_decision": model.updates,
                "last_update_ms": updates[-1]["settlement_recv_ms"] if updates else np.nan,
                **(NO_ORDER if trade is None else trade),
            }
        )
    advance(float("inf"))
    return pd.DataFrame(output), pd.DataFrame(updates), model.state()


def stats(records, cuts):
    output = []
    spans = [("all", records)] + [
        (name, records.loc[records.decision_ms.ge(start) & records.decision_ms.lt(end)])
        for name, start, end in cuts
    ]
    for name, period in spans:
        groups = ["feedback", "execution", "edge_gate", "cap", "scope", "miss_weighting"]
        for keys, trades in period.groupby(groups):
            seen = trades.loc[trades.won.notna()]
            scored = trades.loc[trades.units.gt(0) & trades.pnl.notna()]
            spend = scored.spend.sum()
            output.append(
                {
                    **dict(zip(groups, keys, strict=True)),
                    "period": name,
                    "forecasts": len(seen),
                    "online_brier": (seen.online_probability - seen.won).pow(2).mean(),
                    "market_brier": (seen.market_probability - seen.won).pow(2).mean(),
                    "orders": trades.order_side.notna().sum(),
                    "scored_fills": len(scored),
                    "scored_contracts": int(scored.units.sum()),
                    "net": scored.pnl.sum(),
                    "spend": spend,
                    "return_on_spend": scored.pnl.sum() / spend if spend else np.nan,
                    "unresolved_units": int(trades.loc[trades.pnl.isna(), "units"].sum()),
                }
            )
    return pd.DataFrame(output)


def configurations(compare_per_coin):
    if compare_per_coin:
        for execution in ("quote", "print"):
            yield "shadow", execution, 0.02, MAX_SIZE, "shared", "none"
            yield "orders_and_shadow", execution, 0.02, MAX_SIZE, "shared", "none"
            for weight in ("none", "size", "confidence"):
                yield "orders_and_shadow", execution, 0.02, MAX_SIZE, "per_coin", weight
        return
    for execution in ("quote", "print"):
        for gate, cap in ((0.02, MAX_SIZE), (0.0, MAX_SIZE), (0.02, 1)):
            yield "shadow", execution, gate, cap, "shared", "none"
        yield "fills_after_warmup", execution, 0.02, MAX_SIZE, "shared", "none"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, action="append", required=True)
    parser.add_argument(
        "--window", nargs=3, action="append", default=[], metavar=("NAME", "START_UTC", "END_UTC")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare-per-coin", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    panel = pd.concat([pd.read_parquet(path) for path in args.capture], ignore_index=True)
    if panel.duplicated(["ticker", "decision_ms"]).any():
        parser.error("overlapping captures")
    runs, updates, states = [], [], {}
    for feedback, execution, gate, cap, scope, weight in configurations(args.compare_per_coin):
        key = {
            "feedback": feedback,
            "execution": execution,
            "edge_gate": gate,
            "cap": cap,
            "scope": scope,
            "miss_weighting": weight,
        }
        data, changes, state = replay(
            panel,
            execution,
            feedback,
            gate,
            cap,
            separate=scope == "per_coin",
            miss_weighting=weight,
        )
        runs.append(data.assign(**key))
        updates.append(changes.assign(**key))
        states["_".join(map(str, key.values()))] = state
    records = pd.concat(runs, ignore_index=True)
    cuts = [
        (
            label,
            pd.to_datetime(start, utc=True).value // 1_000_000,
            pd.to_datetime(end, utc=True).value // 1_000_000,
        )
        for label, start, end in args.window
    ]
    report = stats(records, cuts)
    args.output.mkdir(parents=True)
    records.to_parquet(args.output / "orders.parquet", index=False)
    pd.concat(updates, ignore_index=True).to_parquet(args.output / "updates.parquet", index=False)
    report.to_csv(args.output / "results.csv", index=False)
    if args.compare_per_coin:
        assets = [stats(g, cuts).assign(asset=coin) for coin, g in records.groupby("asset")]
        pd.concat(assets, ignore_index=True).to_csv(args.output / "by_asset.csv", index=False)
    (args.output / "final_state.json").write_text(json.dumps(states, indent=2) + "\n")
    print(report.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
