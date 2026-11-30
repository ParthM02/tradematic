"""Download November 9–15 Kalshi 15-minute quotes for the independent signal replay."""

import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd

from .hourly_holdout import get_markets, public_batch
from .public_data import flatten_quotes, quote_batches
from .settlement_replay import ASSETS

START = pd.Timestamp("2026-11-09T00:00Z")
END = pd.Timestamp("2026-11-16T00:00Z")


def download_quotes(raw, item):
    i, batch = item
    opened = pd.to_datetime(batch.open_time, utc=True)
    closed = pd.to_datetime(batch.close_time, utc=True)
    payload = public_batch(
        raw,
        f"quotes_{i:03d}.json.gz",
        {
            "market_tickers": ",".join(batch.ticker),
            "start_ts": int(opened.min().timestamp()),
            "end_ts": int(closed.max().timestamp()) + 60,
            "period_interval": 1,
        },
    )
    opened_at = dict(zip(batch.ticker, opened, strict=True))
    rows = []
    for block in payload["markets"]:
        ticker = block.get("market_ticker", block.get("ticker"))
        matches, _ = flatten_quotes(ticker, block["candlesticks"], opened_at[ticker])
        rows.extend(matches)
    return rows


def coinbase_bars(path):
    bars = []
    for cache in sorted(path.glob("spot_*.json.gz")):
        with gzip.open(cache, "rt") as stream:
            bars.extend(json.load(stream)["payload"])
    data = pd.DataFrame(bars, columns=["time", "low", "high", "open", "close", "volume"])
    data["dt"] = pd.to_datetime(data.time, unit="s", utc=True)
    return (
        data.loc[data.dt.ge(START - pd.Timedelta(hours=2)) & data.dt.lt(END)]
        .sort_values("dt")
        .drop_duplicates("dt")
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--coinbase-cache", type=Path, default=Path("backend/data/hourly_holdout_nov09_16/raw")
    )
    args = ap.parse_args()
    (args.output / "kalshi").mkdir(parents=True, exist_ok=True)
    (args.output / "coinbase").mkdir(exist_ok=True)
    counts = {}
    for asset in ASSETS:
        bars = coinbase_bars(args.coinbase_cache / asset)
        if len(bars) < 10_000:
            raise ValueError(f"Missing Coinbase minute bars for {asset}")
        bars.to_csv(
            args.output / "coinbase" / f"{asset.lower()}usd_m1_bars_coinbase.csv", index=False
        )
        market = get_markets(args.output, asset, START, END, series_suffix="15M")
        market = market.loc[market.ticker.str.startswith(f"KX{asset}15M-")].copy()
        groups = list(quote_batches(market))
        with ThreadPoolExecutor(max_workers=3) as pool:
            pages = pool.map(
                partial(download_quotes, args.output / "raw" / asset), enumerate(groups)
            )
            quoted = pd.DataFrame(row for page in pages for row in page)
        if quoted.empty or quoted.duplicated(["ticker", "end_ts"]).any():
            raise ValueError(f"Invalid quote coverage for {asset}")
        market.to_csv(args.output / "kalshi" / f"markets_{asset}USD.csv", index=False)
        quoted.to_csv(args.output / "kalshi" / f"candles_{asset}USD.csv", index=False)
        counts[asset] = {
            "markets": len(market),
            "quoted": quoted.ticker.nunique(),
            "coinbase_minutes": len(bars),
        }
        print(asset, counts[asset], flush=True)
    (args.output / "manifest.json").write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    main()
