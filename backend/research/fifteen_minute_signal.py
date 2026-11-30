"""Test directional features against after-fee outcomes conditional on a limit fill."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .directional_entries import delayed
from .passive_settlement import tick_inputs
from .settlement_replay import CHECKPOINTS, FEE, MAX_SPREAD, history_panel

ROOTS = (Path("backend/data"), Path("backend/data/fresh_20260815_20260912"))
LAPTOP = Path("backend/data/recorder/parquet")
PI = Path("backend/data/pi_kaggle_refresh_20261119")
HORIZONS = sorted({k + lag for k in CHECKPOINTS for lag in (0, 1, 3)})
BASE = ["limit", "side", "minutes_left", "spread", "book", "book_move1", "book_move3"]
FEATURES = {
    "book": BASE,
    "coinbase": [*BASE, "distance", "spot_move1", "spot_move3"],
    "coinbase_and_peers": [
        *BASE,
        "distance",
        "spot_move1",
        "spot_move3",
        "lag_gap",
        "peer_distance",
        "peer_move",
    ],
}
THRESHOLDS = (0, 0.01, 0.025, 0.05)


def decisions(panel):
    """Make one candidate per side, using only observations available at its clock."""
    p = panel.copy()
    if "known_ms" in p:
        p = p.loc[p.decision_ms.gt(p.known_ms)]
    indexed = p.set_index(["ticker", "minutes_left"])
    frame = p.loc[p.minutes_left.isin(CHECKPOINTS)].copy()
    for lag in (1, 3):
        index = pd.MultiIndex.from_arrays([frame.ticker, frame.minutes_left + lag])
        for col, name in (("spot_z", "spot"), ("book_logit", "book")):
            frame[f"{name}_move{lag}"] = frame[col] - indexed[col].reindex(index).to_numpy()
    peers = frame.pivot(index=["open_ms", "minutes_left"], columns="asset", values="spot_move1")
    levels = frame.pivot(index=["open_ms", "minutes_left"], columns="asset", values="spot_z")
    for asset, g in frame.groupby("asset"):
        clocks = pd.MultiIndex.from_frame(g[["open_ms", "minutes_left"]])
        frame.loc[g.index, "peer_move"] = (
            peers.drop(columns=asset).mean(axis=1).reindex(clocks).to_numpy()
        )
        frame.loc[g.index, "peer_distance"] = (
            levels.drop(columns=asset).mean(axis=1).reindex(clocks).to_numpy()
        )
    # Missing peer quotes remain missing. Every arm sees the same current quote universe.
    frame = frame.loc[frame.midpoint.between(0.05, 0.95) & frame.spread.le(MAX_SPREAD + 1e-9)]
    legs = []
    for side in (1, -1):
        yes = side == 1
        field = "yes_ask" if yes else "no_ask"
        actions = frame.assign(
            side=side,
            yes=yes,
            limit=frame[field],
            book=side * frame.book_logit,
            distance=side * frame.spot_z,
        )
        for col in [
            "book_move1",
            "book_move3",
            "spot_move1",
            "spot_move3",
            "peer_move",
            "peer_distance",
        ]:
            actions[col] *= side
        actions["lag_gap"] = actions.spot_move1 - actions.book_move1
        outcome = actions.result.map({"yes": 1.0, "no": 0.0})
        actions["win"] = outcome if yes else 1 - outcome
        actions["delayed_fill"] = actions[field + "_delayed"].le(actions.limit + 1e-9)
        actions["delayed_price"] = actions[field + "_delayed"]
        legs.append(actions)
    return pd.concat(legs, ignore_index=True)


def learner():
    return HistGradientBoostingClassifier(
        max_leaf_nodes=8,
        min_samples_leaf=120,
        max_iter=100,
        learning_rate=0.055,
        l2_regularization=12,
        random_state=0,
    )


def fit(train, features, *, quoted=False):
    fill_model = learner().fit(train[features], train.delayed_fill)
    matched = train.loc[train.win.notna() & (quoted | train.delayed_fill)]
    win_model = learner().fit(matched[features], matched.win)
    return (fill_model, win_model)


def forecast(rows, features, models):
    fill, win = (m.predict_proba(rows[features])[:, 1] for m in models)
    edge = win - rows.limit - FEE
    return rows.assign(p_fill=fill, p_win=win, edge=edge, score=fill * edge)


def select(rows, threshold):
    signals = rows.loc[rows.edge.ge(threshold) & rows.p_fill.ge(0.20)]
    return (
        signals.sort_values(["decision_ms", "score", "side"], ascending=[True, False, False])
        .drop_duplicates("ticker")
        .copy()
    )


def settle(rows, scenario, book_dir=None):
    if scenario == "100ms":
        actions = delayed(rows, book_dir).rename(columns={"fill": "filled", "entry": "entry_price"})
    else:
        filled = (
            rows.delayed_fill if scenario == "next_minute" else pd.Series(True, index=rows.index)
        )
        price = rows.delayed_price if scenario == "next_minute" else rows.limit
        actions = rows.assign(filled=filled, entry_price=price.where(filled))
    actions["pnl_at_limit"] = (actions.win - actions.limit - FEE).where(actions.filled)
    actions["pnl"] = actions.win - actions.entry_price - FEE
    return actions


def metrics(rows, size_anchor):
    fills = rows.dropna(subset=["pnl_at_limit"])
    weights = (fills.edge / max(size_anchor, 0.01)).clip(0.25, 3)
    costs = fills.limit + FEE
    normalize = costs.sum() / (costs * weights).sum() if len(fills) else np.nan
    draw = fills.groupby("close_ms").pnl_at_limit.sum().cumsum()
    return {
        "attempts": len(rows),
        "fills": len(fills),
        "win_rate": fills.win.mean(),
        "avg_predicted_edge": fills.edge.mean(),
        "pnl_at_limit": fills.pnl_at_limit.sum(),
        "pnl_at_observed_ask": fills.pnl.sum(),
        "equal_cash_sized_pnl": (fills.pnl_at_limit * weights).sum() * normalize,
        "net_per_fill_at_limit": fills.pnl_at_limit.mean(),
        "max_drawdown": (draw.clip(lower=0).cummax() - draw).max(),
    }


def at(text):
    return pd.Timestamp(text, tz="UTC").value // 1_000_000


def split_study(history, venues, *, quoted=False, families=None):
    train = history.loc[history.close_ms.lt(at("2026-06-01"))]
    validation = history.loc[
        history.decision_ms.ge(at("2026-06-01")) & history.close_ms.lt(at("2026-07-01"))
    ]
    domains = [
        (
            "jul_aug",
            history.loc[
                history.decision_ms.ge(at("2026-07-01")) & history.close_ms.lt(at("2026-08-15"))
            ],
            "next_minute",
            None,
        ),
        ("aug_sep_sol", history.loc[history.decision_ms.ge(at("2026-08-15"))], "next_minute", None),
        *venues,
    ]
    if quoted:
        domains += [
            (f"{period}_displayed", panel, "displayed", None)
            for period, panel, _, _ in domains
            if period in {"jul_aug", "aug_sep_sol"}
        ]
    target = "displayed" if quoted else "next_minute"
    audit, results, actions, calibration = [], [], [], []
    for name, features in (FEATURES if families is None else families).items():
        models = fit(train, features, quoted=quoted)
        v = forecast(validation, features, models)
        candidates = []
        for t in THRESHOLDS:
            d = settle(select(v, t), target)
            m = metrics(d, 1)
            a = d.loc[d.close_ms.lt(at("2026-06-16"))].pnl_at_limit.sum()
            b = d.loc[d.decision_ms.ge(at("2026-06-16"))].pnl_at_limit.sum()
            candidates.append(
                {
                    "family": name,
                    "threshold": t,
                    **m,
                    "first_half": a,
                    "second_half": b,
                    "passes": m["fills"] >= 60 and a > 0 and b > 0,
                }
            )
        audit.extend(candidates)
        support = [row for row in candidates if row["passes"]]
        eligible = [row for row in candidates if row["fills"] >= 60]
        chosen = max(support or eligible or candidates, key=lambda r: r["pnl_at_limit"])
        threshold = chosen["threshold"]
        anchor = chosen["avg_predicted_edge"]
        valid_selected = select(v, threshold)
        edges = valid_selected.edge.quantile([0.33, 0.67]).to_numpy()
        for period, panel, scenario, book in domains:
            pred = forecast(panel, features, models)
            matched = (
                pred.loc[pred.delayed_fill & pred.win.notna()]
                if scenario == "next_minute"
                else None
            )
            if matched is not None:
                quotes = pred.loc[pred.yes & pred.win.notna()]
                calibration.append(
                    {
                        "family": name,
                        "period": period,
                        "state_side_fills": len(matched),
                        "brier": (matched.p_win - matched.win).pow(2).mean(),
                        "market_mid_brier": (
                            np.where(matched.yes, matched.midpoint, 1 - matched.midpoint)
                            - matched.win
                        )
                        .pow(2)
                        .mean(),
                        "quoted_checkpoints": len(quotes),
                        "quoted_brier": (quotes.p_win - quotes.win).pow(2).mean(),
                        "quoted_market_brier": (quotes.midpoint - quotes.win).pow(2).mean(),
                        "quoted_accuracy": quotes.p_win.gt(0.5).eq(quotes.win.eq(1)).mean(),
                        "quoted_market_accuracy": quotes.midpoint.gt(0.5)
                        .eq(quotes.win.eq(1))
                        .mean(),
                    }
                )
            attempts = select(pred, threshold)
            selected = settle(attempts, scenario, book).assign(
                family=name,
                period=period,
                threshold=threshold,
                passes_validation=chosen["passes"],
                confidence_band=np.searchsorted(edges, attempts.edge, side="right") + 1,
            )
            results.append(
                {
                    "family": name,
                    "period": period,
                    "threshold": threshold,
                    "passes_validation": chosen["passes"],
                    "max_model_edge": pred.edge.max(),
                    "positive_edge_states": int(pred.edge.gt(0).sum()),
                    **metrics(selected, anchor),
                }
            )
            actions.append(selected)
    return (
        pd.DataFrame(audit),
        pd.DataFrame(results),
        pd.concat(actions, ignore_index=True),
        pd.DataFrame(calibration),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--extra-history", type=Path, help="separate November 9–15 holdout")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    hist = decisions(history_panel(ROOTS, HORIZONS))
    venues = [
        ("laptop", decisions(tick_inputs(LAPTOP, LAPTOP, HORIZONS)), "100ms", LAPTOP),
        (
            "pi",
            decisions(tick_inputs(PI / "parquet_hourly", PI / "parquet_shock", HORIZONS)),
            "100ms",
            PI / "parquet_shock",
        ),
    ]
    if args.extra_history:
        extra = decisions(history_panel([args.extra_history], HORIZONS))
        venues.extend(
            [
                ("nov_09_15_displayed", extra, "displayed", None),
                ("nov_09_15_next_minute", extra, "next_minute", None),
            ]
        )
    with threadpool_limits(limits=3):
        studies = [split_study(hist, venues), split_study(hist, venues, quoted=True)]
    validation, summary, trades, calibration = (
        pd.concat(
            [
                study[i].assign(training_target=target)
                for study, target in zip(studies, ["delayed_fill", "all_quotes"], strict=True)
            ],
            ignore_index=True,
        )
        for i in range(4)
    )
    args.output.mkdir(parents=True)
    validation.to_csv(args.output / "validation.csv", index=False)
    summary.to_csv(args.output / "summary.csv", index=False)
    calibration.to_csv(args.output / "forecast_scores.csv", index=False)
    trades.to_parquet(args.output / "decisions.parquet", index=False)
    confidence = (
        trades.dropna(subset=["pnl_at_limit"])
        .groupby(["training_target", "family", "period", "confidence_band"])
        .pnl_at_limit.agg(["size", "mean", "sum"])
    )
    confidence.to_csv(args.output / "confidence.csv")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
