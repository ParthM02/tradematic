"""Read the repository's Coinbase and Kalshi minute exports."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ASSETS = ("BTC", "ETH", "SOL")
DEFAULT_DATA = Path("backend/data")
MINUTE = 60
WINDOW = 15
LOOKBACK = 32
TIME_BUCKETS = ("15–10m", "10–5m", "5–1m")


def time_bucket(tau):
    """Interior boundary minutes go into the bucket closer to expiry."""
    return np.where(tau > 10, 0, np.where(tau > 5, 1, 2))


def unix_seconds(series):
    return (
        pd.to_datetime(series, utc=True, format="mixed")
        .astype("datetime64[s, UTC]")
        .astype("int64")
    )


@dataclass
class MinuteSource:
    spot: dict[str, pd.DataFrame]
    markets: dict[str, pd.DataFrame]
    candles: dict[str, pd.DataFrame]
    starts: np.ndarray
    audit: dict


def _spot(root, asset):
    columns = ["open", "high", "low", "close", "volume"]
    rows = pd.read_csv(
        root / "coinbase" / f"{asset.lower()}usd_m1_bars_coinbase.csv", usecols=["dt", *columns]
    )
    # Coinbase dt identifies the start of the interval. OHLCV is known at the end.
    rows.index = unix_seconds(rows.pop("dt")) + MINUTE
    if not rows.index.is_unique or (rows.index % MINUTE).any():
        raise ValueError(f"{asset}: Coinbase timestamps must be unique whole UTC minutes")
    return rows.sort_index()


def _market(root, asset):
    rows = pd.read_csv(root / "kalshi" / f"markets_{asset}USD.csv")
    opened, closed = unix_seconds(rows.open_time), unix_seconds(rows.close_time)
    aligned = (closed - opened == WINDOW * MINUTE) & (opened % (WINDOW * MINUTE) == 0)
    listed = rows.ticker.str.startswith(f"KX{asset}15M-", na=False) & aligned
    if "strike_type" in rows:
        listed &= rows.strike_type.eq("greater_or_equal")
    strike = pd.to_numeric(rows.floor_strike, errors="coerce")
    expiry = pd.to_numeric(rows.expiration_value, errors="coerce")
    keep = listed & strike.gt(0) & np.isfinite(strike)
    known = rows.result.isin(["yes", "no"])
    mismatch = keep & known & expiry.gt(0) & ((expiry >= strike) != rows.result.eq("yes"))
    markets = pd.DataFrame(
        {
            "ticker": rows.ticker,
            "opened": opened,
            "strike": strike,
            "outcome": rows.result.map({"yes": 1, "no": 0}),
        }
    ).loc[keep]
    if markets.ticker.duplicated().any() or markets.opened.duplicated().any():
        raise ValueError(f"{asset}: ambiguous market ticker or window")
    return markets.set_index("opened").sort_index(), int(mismatch.sum())


def _candles(root, asset, markets):
    fields = {
        "ticker",
        "end_ts",
        "elapsed_minute",
        "yes_bid",
        "yes_ask",
        "no_bid",
        "no_ask",
        "last_price",
        "volume",
    }
    rows = pd.read_csv(root / "kalshi" / f"candles_{asset}USD.csv", usecols=fields.__contains__)
    rows = rows.merge(
        markets.reset_index()[["ticker", "opened"]], on="ticker", validate="many_to_one"
    )
    elapsed = rows.end_ts - rows.opened
    if (elapsed % MINUTE).any() or not (elapsed == MINUTE * rows.elapsed_minute).all():
        raise ValueError(f"{asset}: Kalshi end_ts disagrees with open_time and elapsed_minute")
    at_or_after_close = int((elapsed >= WINDOW * MINUTE).sum())
    rows = rows.loc[(elapsed >= 0) & (elapsed < WINDOW * MINUTE)].set_index("end_ts")
    if not rows.index.is_unique:
        raise ValueError(f"{asset}: duplicate pre-expiry Kalshi candles")
    if "no_bid" not in rows:
        rows["no_bid"] = (1 - rows.yes_ask).round(4)
    if "no_ask" not in rows:
        rows["no_ask"] = (1 - rows.yes_bid).round(4)
    return rows.sort_index(), at_or_after_close


def read_minutes(root: Path) -> MinuteSource:
    spot, markets, candles, audit = {}, {}, {}, {}
    for asset in ASSETS:
        spot[asset] = _spot(root, asset)
        markets[asset], disagreements = _market(root, asset)
        candles[asset], closed_bars = _candles(root, asset, markets[asset])
        audit[asset] = {
            "spot_rows": len(spot[asset]),
            "markets_with_strikes": len(markets[asset]),
            "markets_with_outcomes": int(markets[asset].outcome.notna().sum()),
            "pre_expiry_candles": len(candles[asset]),
            "excluded_close_or_later": closed_bars,
            "expiry_value_disagreements_official_result_used": disagreements,
        }
    starts = markets[ASSETS[0]].index
    for asset in ASSETS:
        starts = starts.intersection(markets[asset].dropna(subset=["outcome"]).index)
    first_spot = max(s.index.min() for s in spot.values())
    last_spot = min(s.index.max() for s in spot.values())
    starts = starts[(starts >= first_spot) & (starts + (WINDOW - 1) * MINUTE <= last_spot)]
    if starts.empty:
        raise ValueError("No common BTC/ETH/SOL markets overlapping all three Coinbase feeds")
    audit["joint_windows"] = len(starts)
    audit["first_window_utc"] = pd.Timestamp(starts.min(), unit="s", tz="UTC").isoformat()
    audit["last_window_utc"] = pd.Timestamp(starts.max(), unit="s", tz="UTC").isoformat()
    return MinuteSource(spot, markets, candles, starts.to_numpy(dtype=np.int64), audit)
