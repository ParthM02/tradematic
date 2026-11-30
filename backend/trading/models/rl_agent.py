"""Joint PPO actor and value function initialized from the pricing ensemble."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Beta, Categorical
from torch.nn import functional as F

from backend.trading.data.minute import ASSETS, time_bucket
from backend.trading.env.kalshi_15m_env import ASSET_STATE, DOLLAR, FEE, HOLD, PORTFOLIO_STATE


class PortfolioAgent(nn.Module):
    def __init__(self, pricer, hidden, *, quote_prior=True):
        super().__init__()
        self.pricer = pricer
        self.quote_prior = quote_prior
        for member in pricer.members[1:]:
            member.requires_grad_(False)
        self.head = nn.Sequential(
            nn.Linear(len(ASSETS) * (hidden + 2 + ASSET_STATE + 4) + PORTFOLIO_STATE, 96),
            nn.Tanh(),
            nn.Linear(96, 96),
            nn.Tanh(),
        )
        self.direction = nn.Linear(96, len(ASSETS) * 5)
        self.size = nn.Linear(96, len(ASSETS) * 4 * 2)
        self.value = nn.Linear(96, 1)
        nn.init.orthogonal_(self.direction.weight, gain=0.01)
        nn.init.zeros_(self.direction.bias)
        with torch.no_grad():
            self.direction.bias[::5] = 0.25
            if quote_prior:
                nn.init.orthogonal_(self.size.weight, gain=0.01)
                size_bias = self.size.bias.view(len(ASSETS), 4, 2)
                size_bias.zero_()
                size_bias[:, ::2, 1] = 7.0

    def encode(self, history, buckets, frozen_logits=None):
        embedding, logits = self.pricer.members[0](history)
        if frozen_logits is None:
            with torch.no_grad():
                frozen_logits = torch.stack(
                    [member(history)[1] for member in self.pricer.members[1:]]
                )
        probability, uncertainty = self.pricer.combine(
            torch.cat((logits.unsqueeze(0), frozen_logits), dim=0),
            buckets,
            self.pricer.offset(history[:, -1]),
        )
        return torch.cat(
            (embedding, probability.unsqueeze(-1), uncertainty.unsqueeze(-1)), -1
        ), logits

    def policy(self, market, asset, portfolio, quotes, mask):
        combined = torch.cat((market, asset, quotes), dim=-1).flatten(start_dim=1)
        shared = self.head(torch.cat((combined, portfolio), dim=-1))
        direction = self.direction(shared).view(-1, len(ASSETS), 5)
        if self.quote_prior:
            yes = market[..., -2]
            probability = torch.stack((yes, 1 - yes), dim=-1)
            buy_edge = probability - quotes[..., 1::2] - FEE / DOLLAR
            sell_edge = quotes[..., ::2] - probability - FEE / DOLLAR
            buy = 20 * buy_edge.clamp(-0.20, 0.20) - 0.65
            sell = 16 * sell_edge.clamp(-0.20, 0.20) - 0.65
            prior = torch.stack((buy, sell), dim=-1).flatten(start_dim=-2)
            direction = direction + F.pad(prior, (1, 0))
        direction = Categorical(logits=direction.masked_fill(~mask, -torch.inf))
        parameters = self.size(shared).view(-1, len(ASSETS), 4, 2)
        size = Beta(F.softplus(parameters[..., 0]) + 1, F.softplus(parameters[..., 1]) + 1)
        return direction, size, self.value(shared).squeeze(-1)

    def act(self, market, state, deterministic=False):
        direction, size, value = self.policy(market, *state)
        actions = direction.logits.argmax(-1) if deterministic else direction.sample()
        candidates = size.mean if deterministic else size.sample()
        fractions = candidates.gather(-1, (actions - 1).clamp_min(0).unsqueeze(-1)).squeeze(-1)
        fractions = fractions.clamp(1e-5, 1 - 1e-5)
        return actions, fractions, action_log_prob(direction, size, actions, fractions), value


def action_log_prob(direction, size, actions, fractions):
    selected = (actions - 1).clamp_min(0).unsqueeze(-1)
    size_log_prob = size.log_prob(fractions.unsqueeze(-1)).gather(-1, selected).squeeze(-1)
    return (direction.log_prob(actions) + torch.where(actions != HOLD, size_log_prob, 0)).sum(-1)


def portfolio_tensors(observations, device):
    keys = ("asset", "portfolio", "quotes", "action_mask")
    return tuple(
        torch.as_tensor(
            np.stack([obs[key] for obs in observations]),
            device=device,
            dtype=torch.bool if key == "action_mask" else torch.float32,
        )
        for key in keys
    )


@torch.inference_mode()
def market_cache(agent, panel, rows, device, batch_size=512, *, frozen_only=False):
    """Cache market-only outputs for replay or the frozen members for PPO."""
    if frozen_only:
        cache = torch.zeros(
            len(agent.pricer.members) - 1, len(panel.timestamps), len(ASSETS), device=device
        )
    else:
        width = agent.pricer.members[0].output.in_features + 2
        cache = torch.zeros(len(panel.timestamps), len(ASSETS), width, device=device)
    for offset in range(0, len(rows), batch_size):
        selected = rows[offset : offset + batch_size]
        history = torch.from_numpy(panel.inputs(selected)).to(device)
        if frozen_only:
            cache[:, selected] = torch.stack(
                [member(history)[1] for member in agent.pricer.members[1:]]
            )
        else:
            buckets = torch.from_numpy(time_bucket(panel.tau(selected))).to(device)
            cache[selected] = agent.encode(history, buckets)[0]
    return cache


@torch.inference_mode()
def policy_action(agent, market, observation, device):
    state = portfolio_tensors([observation], device)
    direction, size, _ = agent.policy(market.unsqueeze(0), *state)
    action = direction.logits.argmax(dim=-1)
    fractions = size.mean.gather(-1, (action - 1).clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return {"direction": action[0].cpu().numpy(), "size": fractions[0].cpu().numpy()}
