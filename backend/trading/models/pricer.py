"""Shared causal temporal pricing network and calibrated deep ensemble."""

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, logit
from torch import nn
from torch.nn import functional as F

from backend.trading.data.minute import ASSETS, LOOKBACK, TIME_BUCKETS, time_bucket


class Pricer(nn.Module):
    def __init__(self, features, hidden=32, *, anchor_columns=None):
        super().__init__()
        self.anchor_columns = anchor_columns
        self.register_buffer("center", torch.zeros(len(ASSETS), features))
        self.register_buffer("scale", torch.ones(len(ASSETS), features))
        self.project = nn.Linear(features, hidden)
        self.temporal = nn.Sequential(
            *[
                nn.Sequential(nn.Conv1d(hidden, hidden, kernel_size=2, stride=2), nn.GELU())
                for _ in range(LOOKBACK.bit_length() - 1)
            ]
        )
        self.asset_id = nn.Parameter(torch.zeros(len(ASSETS), hidden))
        self.attention = nn.MultiheadAttention(hidden, 4, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.output = nn.Linear(hidden, 1)
        if anchor_columns is not None:
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)

    def offset(self, current):
        if self.anchor_columns is None:
            return None
        mid, available, fallback = self.anchor_columns
        probability = torch.where(
            current[..., available] > 0, current[..., mid], current[..., fallback]
        )
        return probability.clamp(1e-4, 1 - 1e-4).logit().detach()

    def forward(self, history):
        batch, _, assets, _ = history.shape
        projected = self.project(((history - self.center) / self.scale).clamp(-8, 8))
        sequence = projected.permute(0, 2, 3, 1).reshape(batch * assets, -1, LOOKBACK)
        encoded = self.temporal(sequence).squeeze(-1).reshape(batch, assets, -1)
        encoded = encoded + projected[:, -1] + self.asset_id
        peers, _ = self.attention(encoded, encoded, encoded, need_weights=False)
        embedding = self.norm(encoded + peers)
        logits = self.output(embedding).squeeze(-1)
        offset = self.offset(history[:, -1])
        if offset is not None:
            logits = logits + offset
        return embedding, logits


def pricing_loss(logits, labels, buckets, sample_weight=None):
    # 5, 5, and 5 minutes. Explicit bucket normalization also supports uneven batches.
    point_loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    point_loss = point_loss + (logits.sigmoid() - labels).square()
    if sample_weight is None:
        sample_weight = torch.ones_like(point_loss)
    weights = F.one_hot(buckets, len(TIME_BUCKETS)).to(logits.dtype)
    counts = weights.T @ sample_weight.sum(dim=1)
    losses = (weights.T @ (point_loss * sample_weight).sum(dim=1)) / counts.clamp_min(1e-6)
    return losses.sum() / counts.count_nonzero().clamp_min(1)


class PricingEnsemble(nn.Module):
    def __init__(self, features, hidden=32, members=3, *, anchor_columns=None):
        super().__init__()
        if members < 2:
            raise ValueError("At least two independent members are required for uncertainty")
        self.members = nn.ModuleList(
            Pricer(features, hidden, anchor_columns=anchor_columns) for _ in range(members)
        )
        self.register_buffer("temperature", torch.ones(len(TIME_BUCKETS), len(ASSETS)))
        self.register_buffer("bias", torch.zeros(len(TIME_BUCKETS), len(ASSETS)))

    def offset(self, current):
        return self.members[0].offset(current)

    def combine(self, logits, buckets, offset=None):
        temperatures = self.temperature[buckets]
        bias = self.bias[buckets]
        average = logits.sigmoid().mean(dim=0).clamp(1e-6, 1 - 1e-6)
        anchor = 0 if offset is None else offset
        probabilities = (anchor + (average.logit() - anchor) / temperatures + bias).sigmoid()
        member_probabilities = (anchor + (logits - anchor) / temperatures + bias).sigmoid()
        return probabilities, member_probabilities.std(dim=0, unbiased=False)

    def raw(self, history):
        first_embedding, first_logit = self.members[0](history)
        logits = torch.stack([first_logit, *(member(history)[1] for member in self.members[1:])])
        return first_embedding, logits

    def forward(self, history, buckets):
        embedding, logits = self.raw(history)
        probability, uncertainty = self.combine(logits, buckets, self.offset(history[:, -1]))
        return embedding, logits[0], probability, uncertainty

    def fit_calibration(self, raw_probabilities, labels, tau, offset=None):
        scores = logit(np.clip(raw_probabilities, 1e-6, 1 - 1e-6))
        anchored = offset is not None
        offset = np.zeros_like(scores) if offset is None else offset
        scores -= offset
        bins = time_bucket(tau)
        temperatures, biases = np.ones(self.temperature.shape), np.zeros(self.bias.shape)
        for i in range(len(TIME_BUCKETS)):
            selected = bins == i
            for a in range(len(ASSETS)):
                x, y = scores[selected, a], labels[selected, a]
                if len(np.unique(y)) < 2:
                    continue

                def loss(parameters, x, y, anchor):
                    slope, bias = parameters
                    z = anchor + x * slope + bias
                    residual = expit(z) - y
                    return (
                        np.mean(np.logaddexp(0, z) - y * z),
                        np.array([np.mean(x * residual), residual.mean()]),
                    )

                bounds = ((0.05, 2), (0, 0)) if anchored else ((0.1, 10), (-4, 4))
                fitted = minimize(
                    loss, [1, 0], args=(x, y, offset[selected, a]), jac=True, bounds=bounds
                )
                if not fitted.success:
                    raise RuntimeError(
                        f"Calibration failed for {ASSETS[a]}, bucket {i}: {fitted.message}"
                    )
                temperatures[i, a], biases[i, a] = 1 / fitted.x[0], fitted.x[1]
        with torch.no_grad():
            self.temperature.copy_(torch.from_numpy(temperatures))
            self.bias.copy_(torch.from_numpy(biases))


@torch.inference_mode()
def forecast(model, panel, rows, device, batch_size=512):
    """Return calibrated probability, disagreement and uncalibrated ensemble mean."""
    predictions, uncertainties, raw = [], [], []
    model.eval()
    for offset in range(0, len(rows), batch_size):
        indices = rows[offset : offset + batch_size]
        history = torch.from_numpy(panel.inputs(indices)).to(device)
        buckets = torch.from_numpy(time_bucket(panel.tau(indices))).to(device)
        _, logits = model.raw(history)
        probability, uncertainty = model.combine(logits, buckets, model.offset(history[:, -1]))
        predictions.append(probability.cpu().numpy())
        uncertainties.append(uncertainty.cpu().numpy())
        raw.append(logits.sigmoid().mean(dim=0).cpu().numpy())
    return np.concatenate(predictions), np.concatenate(uncertainties), np.concatenate(raw)


def fit_pricer_calibration(model, panel, rows, device, batch_size=512):
    _, _, raw = forecast(model, panel, rows, device, batch_size)
    offset = model.offset(torch.from_numpy(panel.features[rows]))
    model.fit_calibration(
        raw, panel.labels(rows), panel.tau(rows), None if offset is None else offset.numpy()
    )


def market_anchor_columns(names):
    return tuple(
        names.index(name) for name in ("yes_mid", "quote_available", "average_probability")
    )


def load_pricer(path, panel, device):
    state = torch.load(path, map_location=device, weights_only=True)
    if tuple(state["features"]) != panel.names:
        raise ValueError("Pricing checkpoint and panel feature schemas differ")
    mode = state.get("pricer_mode", "direct")
    if mode not in ("direct", "residual"):
        raise ValueError(f"Unknown pricer mode {mode!r}")
    columns = market_anchor_columns(panel.names) if mode == "residual" else None
    model = PricingEnsemble(
        len(panel.names), state["hidden"], state["members"], anchor_columns=columns
    ).to(device)
    model.load_state_dict(state["model"])
    return model.eval(), state
