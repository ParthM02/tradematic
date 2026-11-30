"""Replay a delayed-reward entry policy on one strike crossing per market."""

import argparse
import heapq
from pathlib import Path

import numpy as np
import pandas as pd

from .settlement_replay import FEE, TICK_DELAY
from .strike_online import replay as settlement_replay

ARMS = ("follow", "fade")
EDGE_GATE = 0.02
EXPLORATION = 0.10
RIDGE = 24.0
DISCOUNT = 0.99
ACK = 100
LIMIT_LIFETIME = 2_000


class ReturnEstimate:
    def __init__(self, features):
        self.prior = np.eye(features) * RIDGE
        self.gram = np.zeros((features, features))
        self.target = np.zeros(features)

    def value(self, features):
        return float(features @ np.linalg.solve(self.prior + self.gram, self.target))

    def learn(self, features, residual):
        self.gram = DISCOUNT * self.gram + np.outer(features, features)
        self.target = DISCOUNT * self.target + features * residual


def states(row):
    follow_ask = row.yes_ask if row.side == "yes" else row.no_ask
    fade_ask = row.no_ask if row.side == "yes" else row.yes_ask
    probabilities = np.array([row.forecaster_probability, 1 - row.forecaster_probability])
    asks = np.array([follow_ask, fade_ask])
    values = np.column_stack(
        [
            np.ones(2),
            2 * probabilities - 1,
            2 * asks - 1,
            np.full(2, np.log1p(row.overshoot_bps) - np.log(2)),
            np.full(2, np.log(row.seconds_left / 120) / 2),
            np.full(2, row.asset == "ETH"),
            np.full(2, row.asset == "SOL"),
            np.full(2, 10 * (row.yes_ask + row.no_ask - 1)),
        ]
    )
    return np.clip(values, -3, 3), probabilities - asks - FEE


def preference(values):
    best = int(np.argmax(values))
    return ARMS[best] if values[best] >= EDGE_GATE - 1e-9 else "pass"


def feedback(row, arm, execution):
    if arm == "pass":
        return False, np.nan, 0.0, None
    side = row.side if arm == "follow" else ("no" if row.side == "yes" else "yes")
    capacity = getattr(row, f"{execution}_{side}_capacity")
    if capacity < 1:
        arrival = row.decision_ms + TICK_DELAY + ACK
        return False, np.nan, 0.0, arrival + (LIMIT_LIFETIME if execution == "print" else 0)
    entry = getattr(row, f"{execution}_{side}_price")
    limit = row.yes_ask if side == "yes" else row.no_ask
    if not 0 < entry <= limit + 1e-9:
        raise ValueError("Executable price exceeds the decision limit")
    if pd.isna(row.won) or pd.isna(row.settlement_recv_ms):
        return True, float(entry), np.nan, None
    available = int(row.settlement_recv_ms)
    if available <= row.decision_ms or available < row.close_ms:
        raise ValueError(f"Invalid settlement receipt for {row.ticker}")
    payout = row.won if arm == "follow" else 1 - row.won
    return True, float(entry), payout - entry - FEE, available


def replay(rows, execution, seed=None, exploration=EXPLORATION, learn=True):
    """Learn action values only from the action taken, with one decision per ticker."""
    rows = rows.sort_values(["decision_ms", "ticker"], kind="stable")
    if rows.ticker.duplicated().any() or execution not in ("quote", "print"):
        raise ValueError("Expected one crossing per ticker and a supported execution mode")
    if not 0 <= exploration <= 1:
        raise ValueError("Exploration probability outside [0, 1]")
    rng = np.random.default_rng(seed)
    estimates = {arm: ReturnEstimate(8) for arm in ARMS} if seed is not None and learn else {}
    pending, decisions, updates = [], [], []

    def advance(clock):
        while pending and pending[0][0] < clock:
            received, _, ticker, action, features, prior, reward = heapq.heappop(pending)
            estimates[action].learn(features, reward - prior)
            updates.append(
                {"ticker": ticker, "action": action, "received_ms": received, "reward": reward}
            )

    rate = exploration if seed is not None else 0.0
    for i, row in enumerate(rows.itertuples(index=False)):
        advance(row.decision_ms)
        features, edges = states(row)
        values = edges.copy()
        if estimates:
            values += [estimates[arm].value(x) for arm, x in zip(ARMS, features, strict=True)]
        best = preference(values)
        explored = rate > 0 and rng.random() < rate
        selected = ARMS[int(rng.integers(len(ARMS)))] if explored else best
        propensity = ((1 - rate) if selected == best else 0) + (
            rate / len(ARMS) if selected in ARMS else 0
        )
        filled, price, reward, received = feedback(row, selected, execution)
        if estimates and received is not None:
            j = ARMS.index(selected)
            heapq.heappush(
                pending, (received, i, row.ticker, selected, features[j], edges[j], reward)
            )
        decisions.append(
            {
                "ticker": row.ticker,
                "asset": row.asset,
                "decision_ms": row.decision_ms,
                "action": selected,
                "explored": explored,
                "propensity": propensity,
                "q_follow": values[0],
                "q_fade": values[1],
                "filled": filled,
                "spent": price + FEE if filled else 0.0,
                "pnl": reward,
                "feedback_ms": received if received is not None else np.nan,
                "updates_known": len(updates),
                "last_update_ms": updates[-1]["received_ms"] if updates else np.nan,
            }
        )
    advance(float("inf"))
    return pd.DataFrame(decisions), pd.DataFrame(updates)


def prepared(panel):
    if panel.duplicated(["ticker", "decision_ms"]).any():
        raise ValueError("Overlapping captures")
    first = panel.sort_values(["decision_ms", "ticker"], kind="stable").drop_duplicates("ticker")
    forecasts, _, _ = settlement_replay(first, "print", "shadow", cap=1)
    return first.merge(
        forecasts[["ticker", "online_probability"]].rename(
            columns={"online_probability": "forecaster_probability"}
        ),
        on="ticker",
        validate="one_to_one",
    )


def summarize(orders, windows):
    rows = []
    for name, data in [
        ("all", orders),
        *[
            (name, orders.loc[orders.decision_ms.between(start, end - 1)])
            for name, start, end in windows
        ],
    ]:
        for key, group in data.groupby(["execution", "policy", "seed"]):
            scored = group.loc[group.filled & group.pnl.notna()]
            rows.append(
                {
                    **dict(zip(["execution", "policy", "seed"], key, strict=True)),
                    "window": name,
                    "markets": len(group),
                    "attempts": group.action.ne("pass").sum(),
                    "scored_fills": len(scored),
                    "unresolved_fills": (group.filled & group.pnl.isna()).sum(),
                    "net": scored.pnl.sum(),
                    "spend": scored.spent.sum(),
                    "exploration_net": scored.loc[scored.explored, "pnl"].sum(),
                }
            )
    report = pd.DataFrame(rows)
    reference = report.loc[report.policy.eq("online_rule"), ["execution", "window", "spend"]]
    reference = reference.rename(columns={"spend": "baseline_spend"})
    report = report.merge(reference, on=["execution", "window"], how="left", validate="many_to_one")
    return report.assign(
        net_at_baseline_spend=report.net * report.baseline_spend / report.spend.replace(0, np.nan)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, action="append", required=True)
    parser.add_argument(
        "--window", nargs=3, action="append", default=[], metavar=("NAME", "START_UTC", "END_UTC")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    panel = prepared(pd.concat([pd.read_parquet(path) for path in args.capture], ignore_index=True))
    orders, updates = [], []
    policies = [("online_rule", None, False)] + [
        (policy, seed, learn)
        for seed in range(20)
        for policy, learn in [("bandit", True), ("exploration_control", False)]
    ]
    for execution in ("quote", "print"):
        for policy, seed, learn in policies:
            result, feedback_log = replay(panel, execution, seed, learn=learn)
            key = {
                "execution": execution,
                "policy": policy,
                "seed": -1 if seed is None else seed,
            }
            orders.append(result.assign(**key))
            if len(feedback_log):
                updates.append(feedback_log.assign(**key))
    orders = pd.concat(orders, ignore_index=True)
    windows = [
        (
            name,
            pd.to_datetime(start, utc=True).value // 1_000_000,
            pd.to_datetime(end, utc=True).value // 1_000_000,
        )
        for name, start, end in args.window
    ]
    metrics = summarize(orders, windows)
    report = (
        metrics.groupby(["execution", "window", "policy"])
        .agg(
            seeds=("seed", "size"),
            median_fills=("scored_fills", "median"),
            median_pnl=("net", "median"),
            min_pnl=("net", "min"),
            max_pnl=("net", "max"),
            matched_spend_pnl=("net_at_baseline_spend", "median"),
            median_spend=("spend", "median"),
        )
        .reset_index()
    )
    args.output.mkdir(parents=True)
    orders.to_parquet(args.output / "orders.parquet", index=False)
    pd.concat(updates, ignore_index=True).to_parquet(args.output / "updates.parquet", index=False)
    metrics.to_csv(args.output / "per_seed.csv", index=False)
    report.to_csv(args.output / "results.csv", index=False)
    print(report.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
