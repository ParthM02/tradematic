"""Causal UTC minute panel, chronological partitions, and rolling model inputs."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from backend.trading.data.minute import ASSETS, LOOKBACK, MINUTE, WINDOW, MinuteSource

QUOTES = ["yes_bid", "yes_ask", "no_bid", "no_ask"]
PRICE = "analytic"
VOLATILITY = "rv_15"
BASIS_WINDOWS = 16
SPOT_HISTORY = 120
PURGE_MINUTES = LOOKBACK + SPOT_HISTORY + BASIS_WINDOWS * WINDOW


@dataclass
class Panel:
    timestamps: np.ndarray
    starts: np.ndarray
    features: np.ndarray
    names: tuple[str, ...]
    quotes: np.ndarray
    last_price: np.ndarray
    volume: np.ndarray
    outcomes: np.ndarray
    tickers: np.ndarray

    def column(self, name):
        return self.features[:, :, self.names.index(name)]

    def inputs(self, rows):
        rows = np.asarray(rows)
        offsets = np.arange(1 - LOOKBACK, 1)
        return self.features[rows[..., None] + offsets]

    def labels(self, rows):
        offsets = self.timestamps[rows] % (WINDOW * MINUTE) // MINUTE
        return self.outcomes[rows - offsets]

    def tau(self, rows):
        return WINDOW - self.timestamps[rows] % (WINDOW * MINUTE) // MINUTE

    @staticmethod
    def minutes(starts):
        return (starts[:, None] + np.arange(WINDOW)).ravel()

    def save(self, path: Path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as saved:
            return cls(
                **{
                    key: tuple(saved[key].tolist()) if key == "names" else saved[key]
                    for key in saved
                }
            )


def _spot_features(bars, index):
    bars = bars.reindex(index)
    price_columns = bars[["open", "high", "low", "close"]]
    valid = np.isfinite(price_columns).all(axis=1) & price_columns.gt(0).all(axis=1)
    valid &= bars.high.ge(bars[["open", "close", "low"]].max(axis=1))
    valid &= bars.low.le(bars[["open", "close"]].min(axis=1))
    bars.loc[~valid, :] = np.nan
    log_spot = np.log(bars.close)
    ret = log_spot.diff()
    log_range = np.log(bars.high / bars.low)
    features = {f"return_{h}": log_spot.diff(h) for h in (1, 3, 5, 15, 60)}
    for h in (5, 15, 60):
        features[f"rv_{h}"] = np.sqrt(ret.pow(2).rolling(h).mean())
        features[f"parkinson_{h}"] = np.sqrt(log_range.pow(2).rolling(h).mean() / (4 * np.log(2)))
    vol = np.log1p(bars.volume.where(bars.volume.ge(0)))
    previous = vol.shift().rolling(60, min_periods=20)
    features["spot_volume_z"] = (vol - previous.mean()) / previous.std().clip(lower=1e-8)
    features["spot_range"] = (bars.high - bars.low) / bars.close
    features["spot_available"] = valid.astype(float)
    features["rv_available"] = features["rv_60"].notna().astype(float)
    return bars, pd.DataFrame(features, index=index)


def _asset(source, asset, index, opened, tau):
    bars, features = _spot_features(source.spot[asset], index)
    markets = source.markets[asset]
    strike = pd.Series(markets.strike.reindex(opened).to_numpy(), index=index)
    visible = strike.notna()
    if "known_ms" in markets:
        visible &= markets.known_ms.reindex(opened).to_numpy() < index * 1000
    log_moneyness = np.log(bars.close / strike.where(visible))
    ohlc_average = bars[["open", "high", "low", "close"]].mean(axis=1)
    # The new target is the prior CF index average. Its comparison against the
    # completed Coinbase opening reference is observable without expiry labels.
    opening_basis = np.log(ohlc_average[tau.eq(WINDOW)] / strike[tau.eq(WINDOW)])
    opening_basis_now = pd.Series(opening_basis.reindex(opened).to_numpy(), index=index)
    history = opening_basis.rolling(BASIS_WINDOWS, min_periods=4)
    basis_mean = pd.Series(history.mean().reindex(opened).to_numpy(), index=index)
    basis_noise = pd.Series(history.std().reindex(opened).to_numpy(), index=index)
    if "known_ms" in markets:
        opening_basis_now = opening_basis_now.where(visible)
        basis_mean = basis_mean.where(visible)
        basis_noise = basis_noise.where(visible)
    per_minute_vol = features.rv_60.clip(lower=1e-6)
    z = log_moneyness / (per_minute_vol * np.sqrt(tau))
    # Under Brownian increments, a one-minute terminal average has variance
    # proportional to tau - 2/3. Opening basis dispersion gives a noise proxy.
    average_scale = np.sqrt(per_minute_vol.pow(2) * (tau - 2 / 3) + basis_noise.fillna(0).pow(2))
    adjusted_z = (log_moneyness - basis_mean.fillna(0)) / average_scale
    features = features.assign(
        has_contract=visible.astype(float),
        log_moneyness=log_moneyness,
        tau=tau,
        tau_fraction=tau / WINDOW,
        z=z.clip(-12, 12),
        opening_basis=opening_basis_now,
        trailing_basis=basis_mean,
        basis_noise=basis_noise,
        average_adjusted_z=adjusted_z.clip(-12, 12),
        average_probability=ndtr(adjusted_z),
        analytic=ndtr(z - per_minute_vol * np.sqrt(tau) / 2),
    )

    candle = source.candles[asset].reindex(index)
    quotes = candle[QUOTES].copy()
    valid_quotes = quotes.ge(0).all(axis=1) & quotes.le(1).all(axis=1)
    valid_quotes &= quotes.yes_bid.le(quotes.yes_ask) & quotes.no_bid.le(quotes.no_ask)
    quotes.loc[~valid_quotes] = np.nan
    mid = (quotes.yes_bid + quotes.yes_ask) / 2
    last = candle.last_price.where(candle.last_price.between(0, 1))
    volume = candle.volume.where(candle.volume.ge(0) & np.isfinite(candle.volume))
    previous_vol = volume.shift().rolling(60, min_periods=5).mean()
    return (
        features.assign(
            yes_mid=mid,
            no_mid=(quotes.no_bid + quotes.no_ask) / 2,
            yes_spread=quotes.yes_ask - quotes.yes_bid,
            no_spread=quotes.no_ask - quotes.no_bid,
            mispricing=ndtr(z) - mid,
            quote_available=valid_quotes.astype(float),
            last_price=last,
            volume_available=volume.notna().astype(float),
            kalshi_volume=np.log1p(volume),
            volume_ratio=volume / previous_vol.clip(lower=1),
            velocity_1=mid.diff().where(tau.le(14)),
            velocity_3=mid.diff(3).where(tau.le(12)),
        ),
        quotes.to_numpy(),
        last.to_numpy(),
        volume.fillna(0).to_numpy(),
    )


def build_panel(source: MinuteSource) -> Panel:
    context = PURGE_MINUTES + WINDOW
    index = np.arange(
        source.starts[0] - context * MINUTE, source.starts[-1] + WINDOW * MINUTE, MINUTE
    )
    opened = index // (WINDOW * MINUTE) * (WINDOW * MINUTE)
    tau = pd.Series(WINDOW - (index - opened) // MINUTE, index=index)
    results = [_asset(source, asset, index, opened, tau) for asset in ASSETS]
    frames, quotes, last, volumes = zip(*results, strict=True)
    btc = frames[0]
    btc_var = btc.return_1.rolling(SPOT_HISTORY, min_periods=45).var().clip(lower=1e-12)
    mids = pd.concat([frame.yes_mid for frame in frames], axis=1)
    for frame in frames:
        beta = frame.return_1.rolling(SPOT_HISTORY, min_periods=45).cov(btc.return_1) / btc_var
        frame["btc_return_1"] = btc.return_1
        frame["btc_return_3"] = btc.return_3
        frame["btc_beta"] = beta
        frame["relative_3"] = frame.return_3 - btc.return_3
        frame["residual_3"] = frame.return_3 - beta * btc.return_3
        frame["implied_dispersion"] = mids.std(axis=1, ddof=0).where(mids.count(axis=1).ge(2))
        frame["implied_vs_btc"] = frame.yes_mid - btc.yes_mid
    # Neutral values for missing probabilities, with explicit quote/spot availability.
    for frame in frames:
        frame[["yes_mid", "no_mid", "last_price", "analytic", "average_probability"]] = frame[
            ["yes_mid", "no_mid", "last_price", "analytic", "average_probability"]
        ].fillna(0.5)
    features = np.stack([frame.to_numpy(dtype=np.float32) for frame in frames], axis=1)
    features[~np.isfinite(features)] = 0
    starts = (source.starts - index[0]) // MINUTE
    outcomes = np.full((len(index), len(ASSETS)), -1, dtype=np.int8)
    tickers = []
    for a, asset in enumerate(ASSETS):
        markets = source.markets[asset].loc[source.starts]
        outcomes[starts, a] = markets.outcome.to_numpy(dtype=np.int8)
        tickers.append(markets.ticker.to_numpy(dtype=str))
    return Panel(
        index,
        starts,
        features,
        tuple(frames[0].columns),
        np.stack(quotes, axis=1),
        np.stack(last, axis=1),
        np.stack(volumes, axis=1),
        outcomes,
        np.stack(tickers, axis=1),
    )


def chronological_splits(panel, fractions=(0.55, 0.10, 0.05, 0.05)):
    """Train, selection, calibration, validation, test. Purge complete windows around cuts."""
    if len(fractions) != 4 or min(fractions) <= 0 or sum(fractions) >= 1:
        raise ValueError("Provide four positive fractions totaling less than 1")
    starts = panel.starts
    first, last = starts[0], starts[-1] + WINDOW
    cuts = first + (np.cumsum(fractions) * (last - first)).astype(int)
    lower = [first, *(cuts + PURGE_MINUTES)]
    upper = [*cuts, last]
    splits = {
        name: starts[(starts >= lo) & (starts + WINDOW <= hi)]
        for name, lo, hi in zip(
            ("train", "selection", "calibration", "validation", "test"), lower, upper, strict=True
        )
    }
    if any(len(part) == 0 for part in splits.values()):
        raise ValueError("A chronological split has no complete windows after purging")
    return splits
