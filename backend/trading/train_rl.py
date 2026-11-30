"""Fine-tune the pretrained pricing encoder with a hybrid portfolio PPO policy."""

import argparse
import copy
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from backend.trading.data.minute import time_bucket
from backend.trading.env.kalshi_15m_env import (
    DOLLAR,
    ExecutionConfig,
    Kalshi15mMultiAssetEnv,
    MarketTape,
)
from backend.trading.features.panel import Panel, chronological_splits
from backend.trading.models.pricer import fit_pricer_calibration, load_pricer, pricing_loss
from backend.trading.models.rl_agent import (
    PortfolioAgent,
    action_log_prob,
    market_cache,
    policy_action,
    portfolio_tensors,
)
from backend.trading.train_pricer import panel_id


def _features(panel, rows, device):
    history = torch.from_numpy(panel.inputs(rows)).to(device)
    buckets = torch.from_numpy(time_bucket(panel.tau(rows))).to(device)
    return history, buckets


def _sample(agent, panel, rows, observations, frozen, device):
    history, buckets = _features(panel, rows, device)
    state = portfolio_tensors(observations, device)
    market, _ = agent.encode(history, buckets, frozen[:, rows])
    return agent.act(market, state), state


def collect(agent, envs, observations, panel, frozen, args, device):
    buffer = {
        key: []
        for key in (
            "rows",
            "asset",
            "portfolio",
            "quotes",
            "mask",
            "action",
            "size",
            "log_prob",
            "value",
            "reward",
            "done",
        )
    }
    with torch.no_grad():
        for _ in range(args.rollout):
            rows = np.array([env.row for env in envs])
            (actions, sizes, log_prob, value), state = _sample(
                agent, panel, rows, observations, frozen, device
            )
            next_obs, rewards, terminals = [], [], []
            for env, direction, size in zip(
                envs, actions.cpu().numpy(), sizes.cpu().numpy(), strict=True
            ):
                obs, reward, done, truncated, _ = env.step({"direction": direction, "size": size})
                terminal = done or truncated
                if terminal:
                    obs, _ = env.reset()
                next_obs.append(obs)
                rewards.append(reward * args.reward_scale)
                terminals.append(terminal)
            observations = next_obs
            data = (
                torch.from_numpy(rows).to(device),
                *state,
                actions,
                sizes,
                log_prob,
                value,
                torch.tensor(rewards, device=device),
                torch.tensor(terminals, device=device),
            )
            for key, tensor in zip(buffer, data, strict=True):
                buffer[key].append(tensor)

        data = {key: torch.stack(items) for key, items in buffer.items()}
        rows = np.array([env.row for env in envs])
        _, _, _, next_value = _sample(agent, panel, rows, observations, frozen, device)[0]
        advantage = torch.zeros_like(data["value"])
        tail = torch.zeros_like(next_value)
        for t in reversed(range(args.rollout)):
            live = ~data["done"][t]
            residual = data["reward"][t] + args.gamma * next_value * live - data["value"][t]
            tail = residual + args.gamma * args.gae_lambda * tail * live
            advantage[t] = tail
            next_value = data["value"][t]
        data["return"] = advantage + data["value"]
        data["advantage"] = (advantage - advantage.mean()) / advantage.std(
            unbiased=False
        ).clamp_min(1e-6)
    return {key: value.flatten(0, 1) for key, value in data.items()}, observations


def optimize(agent, optimizer, panel, data, frozen, args, device):
    losses = []
    for _ in range(args.ppo_epochs):
        indices = torch.randperm(len(data["rows"]), device=device)
        for batch in indices.split(args.batch_size):
            sampled = {name: value[batch] for name, value in data.items()}
            rows = sampled["rows"].cpu().numpy()
            history, buckets = _features(panel, rows, device)
            market, logits = agent.encode(history, buckets, frozen[:, rows])
            state = [sampled[key] for key in ("asset", "portfolio", "quotes", "mask")]
            direction, size, value = agent.policy(market, *state)
            log_prob = action_log_prob(direction, size, sampled["action"], sampled["size"])
            ratio = (log_prob - sampled["log_prob"]).exp()
            advantage = sampled["advantage"]
            actor = -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage).mean()
            critic = F.mse_loss(value, sampled["return"])
            # Squashed sizing is ignored on hold actions, as in the joint likelihood.
            entropy = direction.entropy().sum(dim=-1).mean()
            entropy += (direction.probs[..., 1:] * size.entropy()).sum(dim=(-2, -1)).mean()
            y = torch.as_tensor(panel.labels(rows), device=device, dtype=torch.float32)
            auxiliary = pricing_loss(logits, y, buckets)
            loss = actor + 0.5 * critic - args.entropy * entropy + args.auxiliary * auxiliary
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
            optimizer.step()
            losses.append([item.detach().item() for item in (actor, critic, auxiliary)])
    return np.mean(losses, axis=0)


def _validation(agent, tape, starts, device):
    env = Kalshi15mMultiAssetEnv(tape, starts, None)
    obs, _ = env.reset()
    rows = tape.panel.minutes(starts)
    active = tape.session_open[rows] & (tape.panel.tau(rows) > 1)
    cache = market_cache(agent, tape.panel, rows[active], device)
    hold = {"direction": np.zeros(3, dtype=np.int64), "size": np.zeros(3, dtype=np.float32)}
    score, done = 0.0, False
    while not done:
        action = (
            policy_action(agent, cache[env.row], obs, device)
            if obs["action_mask"][:, 1:].any()
            else hold
        )
        obs, reward, done, _, info = env.step(action)
        score += reward
    return score, info["wealth_ticks"] / DOLLAR - tape.config.bankroll


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    panel = Panel.load(args.panel)
    identity = panel_id(panel)
    splits = chronological_splits(panel)
    pricer, checkpoint = load_pricer(args.pricer, panel, device)
    if checkpoint["panel_id"] != identity:
        raise ValueError("Stage 2 training must use the exact Stage 1 panel and splits")
    # Fit the transform seen by PPO on training data only. Stage 1's market-facing
    # calibrator was fitted on a later fold and remains in the Stage 1 checkpoint.
    anchor_rows = panel.minutes(splits["train"][-512:])
    fit_pricer_calibration(pricer, panel, anchor_rows, device)
    agent = PortfolioAgent(
        pricer, checkpoint["hidden"], quote_prior=args.policy_initialization == "edge"
    ).to(device)
    config = ExecutionConfig(
        bankroll=args.bankroll,
        liquidity=tuple(args.liquidity),
        max_asset=args.max_asset,
        max_direction=args.max_direction,
        max_gross=args.max_gross,
        session=args.session,
        drawdown_penalty=args.drawdown_penalty,
        synthetic_spread=args.synthetic_spread,
    )
    tape = MarketTape(panel, config)
    envs = [
        Kalshi15mMultiAssetEnv(tape, splits["train"], args.episode_windows)
        for _ in range(args.environments)
    ]
    observations = [env.reset(seed=args.seed + i)[0] for i, env in enumerate(envs)]
    frozen = market_cache(agent, panel, panel.minutes(splits["train"]), device, frozen_only=True)
    pricing_parameters = list(pricer.members[0].parameters())
    actor_parameters = [p for name, p in agent.named_parameters() if not name.startswith("pricer.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": pricing_parameters, "lr": args.encoder_lr},
            {"params": actor_parameters, "lr": args.lr},
        ]
    )
    best, best_state, metrics = -np.inf, None, []
    # The PPO checkpoint is selected on the later validation fold.
    selection_starts = splits["validation"]
    if args.selection_windows is not None:
        selection_starts = selection_starts[-args.selection_windows :]
    args.output.mkdir(parents=True, exist_ok=True)
    for update in range(1, args.updates + 1):
        data, observations = collect(agent, envs, observations, panel, frozen, args, device)
        actor, critic, auxiliary = optimize(agent, optimizer, panel, data, frozen, args, device)
        line = {
            "update": update,
            "rollout_net_reward": data["reward"].mean().item() / args.reward_scale,
            "actor_loss": actor,
            "critic_loss": critic,
            "auxiliary_pricing_loss": auxiliary,
        }
        if update % args.validate_every == 0 or update == args.updates:
            score, pnl = _validation(agent, tape, selection_starts, device)
            line.update(selection_reward=score, selection_net_pnl=pnl)
            if score > best:
                best, best_state = score, copy.deepcopy(agent.state_dict())
        print(json.dumps(line), flush=True)
        metrics.append(line)
        (args.output / "training.json").write_text(json.dumps(metrics, indent=2) + "\n")

    agent.load_state_dict(best_state)
    # Keep the policy's pricing input scale used during PPO and checkpoint selection.
    # A separate calibration audit of its updated price head uses this fitted transform.
    rows = panel.minutes(splits["calibration"])
    audit_pricer = copy.deepcopy(agent.pricer)
    fit_pricer_calibration(audit_pricer, panel, rows, device)
    torch.save(
        {
            "model": agent.state_dict(),
            "quote_prior": agent.quote_prior,
            "panel_id": identity,
            "features": list(panel.names),
            "hidden": checkpoint["hidden"],
            "members": checkpoint["members"],
            "pricer_mode": checkpoint.get("pricer_mode", "direct"),
            "execution": asdict(config),
            "trained_through": int(panel.timestamps[splits["validation"][-1]]) + 900,
            "audit_temperature": audit_pricer.temperature,
            "audit_bias": audit_pricer.bias,
        },
        args.output / "agent.pt",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "pricer", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--updates", type=int, default=40)
    parser.add_argument("--environments", type=int, default=8)
    parser.add_argument("--episode-windows", type=int, default=96)
    parser.add_argument("--rollout", type=int, default=256)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--validate-every", type=int, default=8)
    parser.add_argument("--selection-windows", type=int)
    parser.add_argument("--seed", type=int, default=186)
    parser.add_argument(
        "--policy-initialization", choices=("edge", "unconditioned"), default="edge"
    )
    parser.add_argument("--reward-scale", type=float, default=10.0)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--encoder-lr", type=float, default=0.00005)
    parser.add_argument("--auxiliary", type=float, default=0.25)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--gae-lambda", type=float, default=0.97)
    parser.add_argument("--bankroll", type=float, default=1000)
    parser.add_argument("--liquidity", type=float, nargs=3, default=(0.15, 0.12, 0.10))
    parser.add_argument("--max-asset", type=float, default=0.10)
    parser.add_argument("--max-direction", type=float, default=0.18)
    parser.add_argument("--max-gross", type=float, default=0.25)
    parser.add_argument("--drawdown-penalty", type=float, default=0.10)
    parser.add_argument("--session", choices=("webull", "continuous"), default="webull")
    parser.add_argument("--synthetic-spread", type=float)
    args = parser.parse_args()
    if (
        min(
            args.updates,
            args.threads,
            args.environments,
            args.episode_windows,
            args.rollout,
            args.ppo_epochs,
            args.batch_size,
            args.validate_every,
        )
        < 1
    ):
        parser.error("Training counts must be positive")
    if args.selection_windows is not None and args.selection_windows < 1:
        parser.error("Selection window count must be positive")
    if not np.isfinite(args.reward_scale) or args.reward_scale <= 0:
        parser.error("Reward scale must be finite and positive")
    train(args)


if __name__ == "__main__":
    main()
