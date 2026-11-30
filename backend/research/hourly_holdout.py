"""Fetch a separate public test week and score the saved hourly settlement model."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from urllib.error import HTTPError

import pandas as pd

from .hourly_ladder import (
    CHECKPOINTS,
    frozen_spot_densities,
    historical_panels,
    hourly_markets,
    pnl_table,
    quote_curves,
    select_entries,
    simulate,
)
from .public_data import COINBASE, KALSHI, cached_json, price_field
from .settlement_replay import ASSETS, FEE, MAX_SPREAD, MIN_EDGE

_request_lock = Lock()
_next_request = 0.0


def public_batch(root, name, params):
    global _next_request
    for attempt in range(5):
        if not (root / name).exists():
            # Reserve a request slot across workers; local cache reads are immediate.
            with _request_lock:
                delay = max(0.0, _next_request - time.monotonic())
                _next_request = time.monotonic() + delay + 0.8
            time.sleep(delay)
        try:
            return cached_json(root, name, KALSHI, "/markets/candlesticks", params)
        except HTTPError as error:
            if error.code != 429 or attempt == 4:
                raise
            retry = error.headers.get("Retry-After", "")
            pause = max(float(retry) if retry.isdecimal() else 0, 30 * (attempt + 1))
            with _request_lock:
                _next_request = max(_next_request, time.monotonic() + pause)
    raise RuntimeError("No response for public quote batch")


def get_markets(root, asset, start, end, *, series_suffix="D"):
    rows = []
    cursor = ""
    seen = set()
    for page in range(250):
        params = {
            "series_ticker": f"KX{asset}{series_suffix}",
            "limit": 1000,
            "min_close_ts": int(start.timestamp()),
            "max_close_ts": int(end.timestamp()),
        }
        if cursor:
            params["cursor"] = cursor
        data = cached_json(
            root / "raw" / asset, f"markets_{page:03d}.json.gz", KALSHI, "/markets", params
        )
        rows.extend(data["markets"])
        cursor = data.get("cursor")
        if not cursor:
            break
        if cursor in seen:
            raise ValueError("Repeated pagination cursor")
        seen.add(cursor)
    else:
        raise ValueError("Market pagination limit reached")
    if not rows:
        raise ValueError(f"No public markets for {asset}")
    columns = [
        "ticker",
        "open_time",
        "close_time",
        "strike_type",
        "floor_strike",
        "expiration_value",
        "result",
    ]
    m = pd.DataFrame(rows)[columns].drop_duplicates("ticker")
    contained = pd.to_datetime(m.open_time, utc=True).ge(start) & pd.to_datetime(
        m.close_time, utc=True
    ).le(end)
    return m.loc[contained].copy()


def get_bars(root, asset, start, end):
    chunks = []
    for i, at in enumerate(
        pd.date_range(start - pd.Timedelta(hours=2), end, freq="4h", inclusive="left")
    ):
        until = min(at + pd.Timedelta(hours=4), end)
        q = {"start": at.isoformat(), "end": until.isoformat(), "granularity": 60}
        ticks = cached_json(
            root / "raw" / asset,
            f"spot_{i:03d}.json.gz",
            COINBASE,
            f"/products/{asset}-USD/candles",
            q,
        )
        chunks.extend(
            [
                {"dt": pd.Timestamp(r[0], unit="s", tz="UTC"), "close": float(r[4])}
                for r in ticks
                if at.timestamp() <= r[0] < until.timestamp()
            ]
        )
    bars = pd.DataFrame(chunks).sort_values("dt")
    if bars.dt.duplicated().any():
        raise ValueError("Duplicate Coinbase minute")
    return bars


def fetch_batch(root, asset, close, i, tickers):
    close_s = int(close // 1000)
    q = {
        "market_tickers": ",".join(tickers),
        "start_ts": close_s - 31 * 60,
        "end_ts": close_s - 4 * 60,
        "period_interval": 1,
    }
    data = public_batch(root / "raw" / asset / "quotes", f"{close_s}_{i:03d}.json.gz", q)
    valid = {close_s - 60 * k for k in (30, 29, 15, 14, 5, 4)}
    rows = []
    for group in data.get("markets", []):
        ticker = group.get("market_ticker", group.get("ticker"))
        if ticker not in tickers:
            raise ValueError("Unexpected quote ticker")
        for bar in group.get("candlesticks", []):
            at = bar["end_period_ts"]
            if at in valid:
                rows.append(
                    {
                        "ticker": ticker,
                        "end_ts": at,
                        "yes_ask": price_field(bar.get("yes_ask")),
                        "yes_bid": price_field(bar.get("yes_bid")),
                    }
                )
    return rows


def download(root, start, end):
    root.mkdir(parents=True, exist_ok=True)
    (root / "coinbase").mkdir(exist_ok=True)
    (root / "kalshi").mkdir(exist_ok=True)
    counts = {}
    for asset in ASSETS:
        m = get_markets(root, asset, start, end)
        m.to_csv(root / "kalshi" / f"markets_hourly_{asset}USD.csv", index=False)
        ladders = hourly_markets(m)
        groups = list(ladders.groupby("close_ms"))
        jobs = [
            (close, i, syms[i : i + 80])
            for close, g in groups
            for syms in [sorted(g.ticker)]
            for i in range(0, len(syms), 80)
        ]
        print(
            f"{asset}: {len(groups)} expiries, {len(ladders):,} strikes, {len(jobs)} quote batches",
            flush=True,
        )
        rows = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i, part in enumerate(
                pool.map(lambda job, asset=asset: fetch_batch(root, asset, *job), jobs), 1
            ):
                rows.extend(part)
                if i % 100 == 0:
                    print(f"{asset} quotes {i}/{len(jobs)}", flush=True)
        if not rows:
            raise ValueError(f"No matched quote timestamps for {asset}")
        quotes = pd.DataFrame(rows)
        if quotes.duplicated(["ticker", "end_ts"]).any():
            raise ValueError("Duplicate quotes")
        quotes.to_csv(root / "kalshi" / f"candles_hourly_{asset}USD.csv", index=False)
        bars = get_bars(root, asset, start, end)
        bars.to_csv(root / "coinbase" / f"{asset.lower()}usd_m1_bars_coinbase.csv", index=False)
        counts[asset] = {
            "expiries": len(groups),
            "strikes": len(ladders),
            "quote_rows": len(quotes),
            "spot_minutes": len(bars),
        }
    (root / "manifest.json").write_text(
        json.dumps({"start": str(start), "end": str(end), "counts": counts}, indent=2) + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    start, end = pd.Timestamp(args.start, tz="UTC"), pd.Timestamp(args.end, tz="UTC")
    if start >= end or args.output.exists():
        p.error("select an ordered holdout and new output")
    config = json.loads(args.model.read_text())
    expected = {
        "entry_fee": FEE,
        "maximum_spread": MAX_SPREAD,
        "minimum_edge": MIN_EDGE,
        "checkpoints_minutes_left": list(CHECKPOINTS),
    }
    densities = frozen_spot_densities(config)
    if pd.Timestamp(config["test_start"], tz="UTC") >= start:
        p.error("holdout precedes frozen model")
    marker = args.data / "manifest.json"
    if marker.exists():
        prior = json.loads(marker.read_text())
        if prior["start"] != str(start) or prior["end"] != str(end):
            p.error("data interval mismatch")
    else:
        download(args.data, start, end)
    _, panel = historical_panels(args.data, start.value // 1_000_000)
    panel = quote_curves(panel, densities)
    entries = select_entries(panel, "spot_distribution")
    if not len(entries):
        raise ValueError("No matched entries on the holdout")
    trades = []
    results = []
    for name, delay in (("displayed", False), ("next_minute_limit", True)):
        t = simulate(entries, delayed=delay, recorded=False).assign(scenario=name)
        trades.append(t)
        summary = pnl_table(t, False)
        settled = t.dropna(subset=["net_pnl"])
        summary["net_at_signal_limit"] = (settled.payout - settled.limit - FEE).sum()
        summary["price_improvement"] = (settled.limit - settled.fill_price).sum()
        # A week-long sample supplies only one complete seven-day block.
        if end - start < pd.Timedelta(days=14):
            summary["lower_95"] = summary["upper_95"] = float("nan")
        results.append({"scenario": name, **summary})
    args.output.mkdir(parents=True)
    actions = pd.concat(trades)
    actions.to_parquet(args.output / "decisions.parquet", index=False)
    days = pd.to_datetime(actions.decision_ms, unit="ms", utc=True).dt.floor("D")
    actions.groupby(["scenario", days]).net_pnl.agg(["size", "count", "sum"]).to_csv(
        args.output / "daily.csv"
    )
    protocol = {
        "start": str(start),
        "end": str(end),
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        **expected,
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    results = pd.DataFrame(results)
    results.to_csv(args.output / "results.csv", index=False)
    coverage = panel.groupby("asset").agg(
        quoted_expiries=("close_ms", "nunique"), quotes=("ticker", "size")
    )
    coverage.to_csv(args.output / "coverage.csv")
    print(results.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
