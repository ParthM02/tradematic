"""Replay matched execution for PPO and the two fractional Kelly baselines."""

import argparse
import copy
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from backend.trading.calibration import calibration_report
from backend.trading.data.minute import ASSETS, MINUTE, TIME_BUCKETS, WINDOW, time_bucket
from backend.trading.env.kalshi_15m_env import (
    BUY_NO,
    BUY_YES,
    DOLLAR,
    FEE,
    ExecutionConfig,
    Kalshi15mMultiAssetEnv,
    MarketTape,
)
from backend.trading.features.panel import PRICE, VOLATILITY, Panel, chronological_splits
from backend.trading.models.pricer import forecast, load_pricer
from backend.trading.models.rl_agent import PortfolioAgent, market_cache, policy_action
from backend.trading.train_pricer import panel_id

HOLD_ACTION = {
    "direction": np.zeros(len(ASSETS), dtype=np.int64),
    "size": np.zeros(len(ASSETS), dtype=np.float32),
}
PRICE_BUCKETS = ("<25¢", "25–50¢", "50–75¢", "75–90¢", ">90¢")
VOL_BUCKETS = ("low", "medium", "high")
DAY = 86_400


def kelly_action(env, obs, forecasts, *, analytical=False, fraction=0.25, haircut=0.5):
    p = np.column_stack((forecasts, 1 - forecasts))
    quotes = obs["quotes"].reshape(len(ASSETS), 2, 2)
    bids, asks = quotes[..., 0], quotes[..., 1]
    all_in = asks + FEE / DOLLAR
    edge = p - all_in
    legal = obs["action_mask"][:, [BUY_YES, BUY_NO]].astype(bool)
    legal &= edge > 0
    if analytical:
        spread, mid = asks - bids, (asks + bids) / 2
        legal &= p - mid > FEE / DOLLAR + spread
        legal &= env.panel.features[env.row, :, env.panel.names.index("rv_available")][:, None] > 0
    # A static Kelly target is reduced by contracts already held.
    wealth = env.wealth
    room = env.asset_room(wealth)
    direction = HOLD_ACTION["direction"].copy()
    size = HOLD_ACTION["size"].copy()
    side = np.where(legal, edge, -np.inf).argmax(axis=1)
    assets = np.arange(len(ASSETS))
    selected = legal[assets, side] & (env.quantity[assets, 1 - side] == 0) & (room > 0)
    for asset in np.flatnonzero(selected):
        s = side[asset]
        kelly = max(0, fraction * edge[asset, s] / max(1e-6, 1 - all_in[asset, s]))
        if not analytical:
            same = np.count_nonzero(selected & (side == s)) - 1
            kelly /= 1 + haircut * same
        desired = kelly * wealth - env.committed[asset, s]
        if desired >= all_in[asset, s] * DOLLAR:
            direction[asset] = BUY_NO if s else BUY_YES
            size[asset] = min(desired / room[asset], 1)
    return {"direction": direction, "size": size}


def replay(tape, starts, decide):
    env = Kalshi15mMultiAssetEnv(tape, starts, None, log=True)
    obs, _ = env.reset()
    timeline, done = [], False
    while not done:
        action = decide(env, obs) if obs["action_mask"][:, 1:].any() else HOLD_ACTION
        obs, reward, done, _, info = env.step(action)
        timeline.append({**info, "reward": reward})
    equity = pd.DataFrame(timeline)
    fills = pd.DataFrame(
        env.fills,
        columns=[
            "asset",
            "ticker",
            "side",
            "order",
            "decision_ts",
            "fill_ts",
            "price",
            "qty",
            "fees_ticks",
            "synthetic",
            "bar_volume",
        ],
    )
    trades = pd.DataFrame(
        env.closed,
        columns=[
            "asset",
            "ticker",
            "side",
            "qty",
            "entry_ts",
            "exit_ts",
            "entry_price",
            "exit_price",
            "gross_ticks",
            "fees_ticks",
            "settlement",
            "tau",
            "volatility",
        ],
    )
    trades["net_ticks"] = trades.gross_ticks - trades.fees_ticks
    initial = round(tape.config.bankroll * DOLLAR)
    assert equity.wealth_ticks.iloc[-1] - initial == trades.net_ticks.sum()
    assert equity.fees_ticks.iloc[-1] == fills.fees_ticks.sum() == trades.fees_ticks.sum()
    return equity, fills, trades


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def trade_metrics(trades):
    net = trades.net_ticks
    qty = trades.qty
    settled = trades.loc[trades.settlement.astype(bool)]
    n = int(qty.sum())
    n_settled = int(settled.qty.sum())
    profits, losses = net[net > 0].sum(), -net[net < 0].sum()
    gross, fees = trades.gross_ticks.sum(), trades.fees_ticks.sum()
    return {
        "closed_lots": len(trades),
        "contracts": n,
        "gross_pnl": gross / DOLLAR,
        "net_pnl": net.sum() / DOLLAR,
        "profit_factor": profits / losses if losses else (np.inf if profits else np.nan),
        "net_win_rate": _ratio(qty[net > 0].sum(), n),
        "settlement_win_rate": _ratio(settled.qty[settled.exit_price.eq(1)].sum(), n_settled),
        "settlement_breakeven_win_rate": _ratio(
            (settled.qty * (settled.entry_price + FEE / DOLLAR)).sum(), n_settled
        ),
        "fees": fees / DOLLAR,
        "fees_pct_abs_gross_pnl": 100 * _ratio(fees, abs(gross)),
        "held_to_settlement_pct": 100 * _ratio(n_settled, n),
        "closed_early_pct": 100 * _ratio(n - n_settled, n),
    }


def portfolio_metrics(equity, trades, initial):
    # Equity at UTC midnight belongs to the UTC session that just ended.
    daily = equity.groupby((equity.timestamp - 1) // DAY).wealth_ticks.last().sort_index()
    daily = daily.reindex(range(daily.index[0], daily.index[-1] + 1)).ffill()
    previous = daily.shift(fill_value=initial)
    rets = daily / previous - 1
    downside = np.sqrt(np.minimum(rets, 0).pow(2).mean())
    risk = {
        "final_wealth": daily.iloc[-1] / DOLLAR,
        "return_pct": 100 * (daily.iloc[-1] / initial - 1),
        "daily_sharpe": np.sqrt(365) * _ratio(rets.mean(), rets.std()),
        "daily_sortino": np.sqrt(365) * _ratio(rets.mean(), downside),
        "max_drawdown": equity.drawdown.max(),
        "calendar_days": len(rets),
        "covered_utc_days": equity.timestamp.sub(1).floordiv(DAY).nunique(),
        "objective": equity.reward.sum(),
    }
    records = pd.DataFrame(
        {
            "date_utc": pd.to_datetime(daily.index * DAY, unit="s", utc=True),
            "equity": daily.to_numpy() / DOLLAR,
            "return": rets.to_numpy(),
        }
    )
    return {**trade_metrics(trades), **risk}, records


def breakdowns(trades, thresholds):
    tau = np.asarray(TIME_BUCKETS)[time_bucket(trades.tau.to_numpy())]
    prices = trades.entry_price.to_numpy()
    price_buckets = np.searchsorted([0.25, 0.5, 0.75, 0.90], prices, side="right")
    price_buckets[prices == 0.90] = 3
    regimes = [
        VOL_BUCKETS[np.searchsorted(thresholds[symbol], vol, side="right")]
        if vol > 0
        else "unavailable"
        for symbol, vol in zip(trades.asset, trades.volatility, strict=True)
    ]
    segments = []
    for dimension, values, bins in (
        ("asset", trades.asset, ASSETS),
        ("time_remaining", tau, TIME_BUCKETS),
        ("entry_price", np.asarray(PRICE_BUCKETS)[price_buckets], PRICE_BUCKETS),
        ("volatility", regimes, (*VOL_BUCKETS, "unavailable")),
    ):
        labels = np.asarray(values)
        for bucket in bins:
            segments.append(
                {
                    "dimension": dimension,
                    "bucket": bucket,
                    **trade_metrics(trades[labels == bucket]),
                }
            )
    return pd.DataFrame(segments)


def order_audit(fills, trades):
    rows = []
    for asset in ASSETS:
        orders = fills.loc[fills.asset.eq(asset)]
        metrics = trade_metrics(trades.loc[trades.asset.eq(asset)])
        rows.append(
            {
                "asset": asset,
                "executed_orders": len(orders),
                "avg_order_contracts": orders.qty.mean(),
                "avg_buy_contracts": orders.qty.loc[orders.order.eq("buy")].mean(),
                "avg_sell_contracts": orders.qty.loc[orders.order.eq("sell")].mean(),
                "synthetic_orders": int(orders.synthetic.sum()),
                "gross_pnl": metrics["gross_pnl"],
                **{
                    name: metrics[name]
                    for name in (
                        "fees",
                        "fees_pct_abs_gross_pnl",
                        "held_to_settlement_pct",
                        "closed_early_pct",
                    )
                },
            }
        )
    return pd.DataFrame(rows)


def evaluate(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    primary = Panel.load(args.panel)
    splits = chronological_splits(primary)
    identity = panel_id(primary)
    stage1, priced = load_pricer(args.pricer, primary, device)
    state = torch.load(args.agent, weights_only=True, map_location=device)
    if priced["panel_id"] != identity or state["panel_id"] != identity:
        raise ValueError("Evaluation requires the original training panel")
    if tuple(state["features"]) != primary.names:
        raise ValueError("PPO checkpoint and primary panel feature schemas differ")
    if state.get("pricer_mode", "direct") != priced.get("pricer_mode", "direct"):
        raise ValueError("PPO checkpoint and Stage 1 checkpoint use different pricing modes")
    agent = (
        PortfolioAgent(
            copy.deepcopy(stage1), state["hidden"], quote_prior=state.get("quote_prior", False)
        )
        .to(device)
        .eval()
    )
    agent.load_state_dict(state["model"])
    config = ExecutionConfig(**state["execution"])

    panel, starts = primary, splits["test"]
    if args.external_panel:
        panel = Panel.load(args.external_panel)
        starts = panel.starts
        if panel.names != primary.names or panel.timestamps[starts[0]] <= primary.timestamps[-1]:
            raise ValueError(
                "External panel must match features and start after the original panel"
            )
    if panel.timestamps[starts[0]] < state["trained_through"]:
        raise ValueError("Trading evaluation period overlaps model development")
    tape = MarketTape(panel, config)
    rows = panel.minutes(starts)
    train_vol = primary.column(VOLATILITY)[primary.minutes(splits["train"])]
    thresholds = {
        symbol: np.quantile(train_vol[train_vol[:, a] > 0, a], (1 / 3, 2 / 3))
        for a, symbol in enumerate(ASSETS)
    }

    stage1_p, stage1_u, _ = forecast(stage1, panel, rows, device)
    agent_market = market_cache(agent, panel, rows, device)
    deployed = agent_market[rows, :, -2:].cpu().numpy()
    audit = copy.deepcopy(agent.pricer)
    audit.temperature.copy_(state["audit_temperature"])
    audit.bias.copy_(state["audit_bias"])
    audited_p, _, _ = forecast(audit, panel, rows, device)
    mid = panel.quotes[rows, :, :2].mean(axis=-1)
    probabilities = {
        "Kalshi mid": mid,
        "Neural pricer": stage1_p,
        "PPO pricer": deployed[:, :, 0],
        "PPO pricer recalibrated": audited_p,
    }
    calibration_report(
        probabilities,
        panel.labels(rows),
        panel.tau(rows),
        args.output,
        comparison_mask=np.isfinite(mid),
    )
    preds = pd.DataFrame(
        {
            "timestamp": np.repeat(panel.timestamps[rows], len(ASSETS)),
            "asset": np.tile(ASSETS, len(rows)),
            "tau": np.repeat(panel.tau(rows), len(ASSETS)),
            "outcome": panel.labels(rows).ravel(),
            "kalshi_mid": mid.ravel(),
            "neural_price": stage1_p.ravel(),
            "neural_uncertainty": stage1_u.ravel(),
            "ppo_price": deployed[:, :, 0].ravel(),
            "ppo_uncertainty": deployed[:, :, 1].ravel(),
            "ppo_price_recalibrated": audited_p.ravel(),
        }
    )
    preds.to_parquet(args.output / "forecasts.parquet", index=False)

    neural = np.full((len(panel.timestamps), len(ASSETS)), np.nan)
    neural[rows] = stage1_p
    analytical = panel.column(PRICE)
    methods = {
        "analytical_kelly": lambda env, obs: kelly_action(
            env, obs, analytical[env.row], analytical=True, fraction=args.kelly_fraction
        ),
        "neural_correlated_kelly": lambda env, obs: kelly_action(
            env,
            obs,
            neural[env.row],
            fraction=args.kelly_fraction,
            haircut=args.correlation_haircut,
        ),
        "ppo": lambda env, obs: policy_action(agent, agent_market[env.row], obs, device),
    }
    summary, segments, order_details = [], [], []
    for name, decide in methods.items():
        equity, fills, trades = replay(tape, starts, decide)
        stats, daily = portfolio_metrics(equity, trades, round(config.bankroll * DOLLAR))
        summary.append({"strategy": name, **stats})
        segments.append(breakdowns(trades, thresholds).assign(strategy=name))
        order_details.append(order_audit(fills, trades).assign(strategy=name))
        daily.to_csv(args.output / f"{name}_daily.csv", index=False)
        for label, records in (("equity", equity), ("fills", fills), ("trades", trades)):
            records.to_parquet(args.output / f"{name}_{label}.parquet", index=False)
        print(f"{name} net PnL ${stats['net_pnl']:,.2f}, fees ${stats['fees']:,.2f}", flush=True)
    pd.DataFrame(summary).to_csv(args.output / "performance.csv", index=False)
    pd.concat(segments).to_csv(args.output / "breakdowns.csv", index=False)
    pd.concat(order_details).to_csv(args.output / "execution.csv", index=False)
    metadata = {
        "execution": asdict(config),
        "kelly_fraction": args.kelly_fraction,
        "kelly_correlation_haircut": args.correlation_haircut,
        "windows": len(starts),
        "missing_windows": int((starts[-1] - starts[0]) // WINDOW + 1 - len(starts)),
        "first_window_utc": pd.Timestamp(
            panel.timestamps[starts[0]], unit="s", tz="UTC"
        ).isoformat(),
        "last_close_utc": pd.Timestamp(
            panel.timestamps[starts[-1]] + WINDOW * MINUTE, unit="s", tz="UTC"
        ).isoformat(),
        "train_realized_volatility_terciles": {
            symbol: values.tolist() for symbol, values in thresholds.items()
        },
    }
    (args.output / "evaluation.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "pricer", "agent", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--external-panel", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--kelly-fraction", type=float, default=0.25)
    parser.add_argument("--correlation-haircut", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 < args.kelly_fraction <= 1 or not args.correlation_haircut >= 0 or args.threads < 1:
        parser.error("Use a Kelly fraction in (0, 1], nonnegative haircut and positive threads")
    evaluate(args)


if __name__ == "__main__":
    main()
