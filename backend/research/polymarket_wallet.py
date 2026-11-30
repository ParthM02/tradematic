"""Compare a public Polymarket wallet's buy entries across price bands and dates."""

import argparse
import json
import re
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd

DATA_API = "https://data-api.polymarket.com/v2"
DEFAULT_WALLET = "0xa6657ab4eb9d92c8bbfb1d1d52ce7205e4ca01e3"
BANDS = ["low", "medium", "high", "low_medium"]
INVENTORY_OPS = (
    "SPLIT",
    "MERGE",
    "CONVERSION",
    "MIGRATION",
    "DIRECTIONAL_SPLIT",
    "DIRECTIONAL_MERGE",
    "THRESHOLD_COMPOSE",
    "THRESHOLD_DECOMPOSE",
)


def fetch(path, params, *, base=DATA_API):
    request = Request(
        f"{base}/{path}?{urlencode(params, doseq=True)}",
        headers={"Accept": "application/json", "User-Agent": "tradematic-wallet-research/1"},
    )
    for attempt in range(4):
        try:
            with urlopen(request, timeout=30) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            delay = error.headers.get("Retry-After", "")
            time.sleep(min(45, max(2**attempt, int(delay) if delay.isdecimal() else 0)))
        except (URLError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("Request ended without a response")


def activity(wallet, start, end):
    filters = {
        "user": wallet,
        "start": start,
        "end": end,
        "limit": 1000,
        "sort_direction": "DESC",
        "type": ",".join(("TRADE", "REDEEM", *INVENTORY_OPS)),
    }
    seen = set()
    rows = []
    while True:
        page = fetch("activity", filters)
        rows.extend(page["data"])
        cursor = page["pagination"]["next_cursor"]
        if not cursor:
            return rows
        if cursor in seen:
            raise ValueError("Polymarket repeated an activity cursor")
        seen.add(cursor)
        filters["cursor"] = cursor
        if len(seen) % 25 == 0:
            print(f"Downloaded {len(rows):,} wallet activity rows", flush=True)


def resolutions(conditions):
    rows = {}
    keys = sorted(conditions)
    for offset in range(0, len(keys), 20):
        batch = keys[offset : offset + 20]
        for item in fetch("resolutions", {"condition": ",".join(batch)})["data"]:
            condition = item["condition_id"].lower()
            if condition in rows:
                raise ValueError(f"Multiple resolution rows for {condition}")
            rows[condition] = item
        if offset and offset % 1000 == 0:
            print(f"Checked resolution for {offset:,} of {len(keys):,} markets", flush=True)
    return rows


def payout_vector(item, as_of):
    if not item:
        return None
    weights, resolved_at = item.get("payouts"), item.get("resolved_at")
    if not weights or not resolved_at:
        return None
    if str(resolved_at).isdigit():
        ts = datetime.fromtimestamp(int(resolved_at), UTC)
    else:
        ts = datetime.fromisoformat(str(resolved_at))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
    if ts > as_of:
        return None
    values = np.asarray(weights, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
        raise ValueError(f"Invalid payout vector for {item['condition_id']}")
    return values / values.sum()


def buy_rows(rows, pattern):
    buys = [
        r
        for r in rows
        if r["type"] == "TRADE"
        and r.get("side") == "BUY"
        and (pattern is None or pattern.search(r.get("slug") or ""))
    ]
    if not buys:
        raise ValueError("No BUY fills matched this wallet, period and market filter")
    d = pd.DataFrame(buys)
    d["condition_id"] = d.condition_id.str.lower()
    for col in ("price", "size", "usdc_size", "outcome_index"):
        d[col] = pd.to_numeric(d[col], errors="raise")
    valid = (
        d.price.between(0, 1)
        & d["size"].gt(0)
        & np.isfinite(d["size"])
        & d.usdc_size.gt(0)
        & np.isfinite(d.usdc_size)
        & d.outcome_index.ge(0)
        & d.outcome_index.mod(1).eq(0)
        & d.condition_id.str.fullmatch(r"0x[0-9a-f]{64}", na=False)
        & d.token_id.notna()
    )
    if not valid.all():
        raise ValueError(
            f"{(~valid).sum()} BUY rows have invalid price, size, cost or outcome identifiers"
        )
    return d


def positions(buys, activity_rows, resolved, as_of, zone, low, high):
    # The API returns descending block timestamp and sequence. Reverse the
    # feed before grouping so same-second fills keep their chronological order.
    buys = buys.iloc[::-1].sort_values("timestamp", kind="stable").copy()
    buys["day"] = pd.to_datetime(buys.timestamp, unit="s", utc=True).dt.tz_convert(zone).dt.date
    buys["band"] = np.select(
        [buys.price.lt(low), buys.price.lt(high)], ["low", "medium"], default="high"
    )
    buys["price_times_shares"] = buys.price * buys["size"]
    buys["fee_basis_shares"] = buys.price_times_shares * (1 - buys.price)
    # Combine low and medium from fills before aggregating so a token is counted
    # only once per day in the combined comparison.
    buys = pd.concat(
        [buys, buys.loc[buys.price.lt(high)].assign(band="low_medium")], ignore_index=True
    )
    keys = ["day", "band", "condition_id", "token_id"]
    d = buys.groupby(keys, as_index=False).agg(
        slug=("slug", "first"),
        outcome=("outcome", "first"),
        outcome_index=("outcome_index", "first"),
        fills=("size", "size"),
        shares=("size", "sum"),
        cost=("usdc_size", "sum"),
        price_times_shares=("price_times_shares", "sum"),
        fee_basis_shares=("fee_basis_shares", "sum"),
        first_fill_price=("price", "first"),
    )
    d["entry_price"] = d.price_times_shares / d.shares
    d["cash_break_even_per_share"] = d.cost / d.shares
    pays = {k: payout_vector(r, as_of) for k, r in resolved.items()}
    d["resolved_outcomes"] = d.condition_id.map(
        {k: len(values) for k, values in pays.items() if values is not None}
    )
    payout = []
    for r in d.itertuples():
        values = pays.get(r.condition_id)
        index = int(r.outcome_index)
        if values is not None and index >= len(values):
            raise ValueError(
                f"Outcome index {index} exceeds the payout vector for {r.condition_id}"
            )
        payout.append(values[index] if values is not None else np.nan)
    d["payout_per_share"] = payout
    d["hold_pnl"] = d.shares * d.payout_per_share - d.cost

    sells = {
        (r["condition_id"].lower(), r.get("token_id"))
        for r in activity_rows
        if r["type"] == "TRADE" and r.get("side") == "SELL" and r.get("condition_id")
    }
    operations = {
        r["condition_id"].lower()
        for r in activity_rows
        if r["type"] in INVENTORY_OPS and r.get("condition_id")
    }
    buys_by_market = buys.groupby("condition_id").token_id.nunique()
    d["observed_sell"] = pd.MultiIndex.from_frame(d[["condition_id", "token_id"]]).isin(sells)
    d["observed_inventory_operation"] = d.condition_id.isin(operations)
    d["observed_both_sides_bought"] = d.condition_id.map(buys_by_market).gt(1)
    return d.drop(columns="price_times_shares")


def stats(group):
    settled = group.loc[group.payout_per_share.notna()]
    wins = settled.payout_per_share.eq(1).sum()
    losses = settled.payout_per_share.eq(0).sum()
    cost = settled.cost.sum()
    pnl = settled.hold_pnl.sum() if len(settled) else np.nan
    return {
        "outcome_entries": len(group),
        "markets": group.condition_id.nunique(),
        "fills": int(group.fills.sum()),
        "resolved": len(settled),
        "wins": int(wins),
        "losses": int(losses),
        "partial_payouts": int(len(settled) - wins - losses),
        "unresolved": len(group) - len(settled),
        "loss_rate": losses / len(settled) if len(settled) else np.nan,
        "mean_payout": settled.payout_per_share.mean(),
        "mean_entry_price": settled.entry_price.mean(),
        "mean_payout_minus_entry": (settled.payout_per_share - settled.entry_price).mean(),
        "resolved_cost": cost,
        "hold_pnl": pnl,
        "hold_roi": pnl / cost if cost else np.nan,
        "entries_with_observed_sells": int(group.observed_sell.sum()),
        "entries_with_inventory_operations": int(group.observed_inventory_operation.sum()),
        "entries_in_two_sided_markets": int(group.observed_both_sides_bought.sum()),
    }


def grouped(frame, keys):
    return pd.DataFrame(
        [
            dict(zip(keys, labels, strict=True)) | stats(group)
            for labels, group in frame.groupby(keys, sort=True)
        ]
    )


def reports(entries, today, days):
    daily = grouped(entries, ["day", "band"])
    records = []
    periods = [("today", 0)]
    if days > 7:
        periods.append(("prior_7d", 7))
    periods.append((f"prior_{days}d", days))
    for period, length in periods:
        if length == 0:
            sample = entries.loc[entries.day.eq(today)]
        else:
            sample = entries.loc[
                entries.day.lt(today) & entries.day.ge(today - timedelta(days=length))
            ]
        for band in BANDS:
            s = daily.loc[daily.band.eq(band) & daily.day.isin(sample.day.unique())]
            resolved = s.loc[s.resolved.gt(0)]
            records.append(
                {
                    "period": period,
                    "band": band,
                    **stats(sample.loc[sample.band.eq(band)]),
                    "days_with_resolved_entries": len(resolved),
                    "days_majority_lost": int(resolved.loss_rate.gt(0.5).sum()),
                    "days_negative_hold_pnl": int(resolved.hold_pnl.lt(0).sum()),
                }
            )
    # Week index is based on a position's local entry date.
    weekly = grouped(
        entries.assign(week=entries.day.map(lambda d: d - timedelta(days=d.weekday()))),
        ["week", "band"],
    )
    return pd.DataFrame(records), daily, weekly


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wallet", nargs="?", default=DEFAULT_WALLET)
    p.add_argument(
        "--days", type=int, default=30, help="complete local dates before the current date"
    )
    p.add_argument("--timezone", default="America/Chicago")
    p.add_argument("--as-of", help="analysis cutoff as an ISO timestamp, default now")
    p.add_argument("--low-below", type=float, default=0.35)
    p.add_argument("--high-from", type=float, default=0.65)
    p.add_argument("--slug-regex", help="restrict market slugs, for example '-15m-'")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if not re.fullmatch("0x[0-9a-fA-F]{40}", args.wallet):
        p.error("wallet must be a 20-byte hexadecimal address")
    if args.days < 1 or not 0 < args.low_below < args.high_from < 1:
        p.error("days must be positive and the price cutoffs must be ordered between zero and one")
    if args.output.exists():
        p.error("choose a new output directory")
    try:
        zone = ZoneInfo(args.timezone)
        as_of = datetime.fromisoformat(args.as_of) if args.as_of else datetime.now(UTC)
        pattern = re.compile(args.slug_regex, re.IGNORECASE) if args.slug_regex else None
    except (ValueError, re.error, ZoneInfoNotFoundError) as error:
        p.error(str(error))
    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=zone)
    today = as_of.astimezone(zone).date()
    first = today - timedelta(days=args.days)
    start = int(datetime.combine(first, datetime.min.time(), zone).timestamp())
    raw = activity(args.wallet.lower(), start, int(as_of.timestamp()))
    buys = buy_rows(raw, pattern)
    conditions = buys.condition_id.unique()
    print(
        f"{len(buys):,} buy fills across {len(conditions):,} markets. Checking official resolution.",
        flush=True,
    )
    resolved = resolutions(conditions)
    entries = positions(buys, raw, resolved, as_of, zone, args.low_below, args.high_from)
    summary, daily, weekly = reports(entries, today, args.days)
    args.output.mkdir(parents=True)
    for name, frame in (
        ("summary", summary),
        ("daily", daily),
        ("weekly", weekly),
        ("entries", entries),
    ):
        frame.to_csv(args.output / f"{name}.csv", index=False)
    metadata = {
        "wallet": args.wallet.lower(),
        "timezone": args.timezone,
        "first_entry_date": first.isoformat(),
        "as_of": as_of.isoformat(),
        "latest_buy": datetime.fromtimestamp(int(buys.timestamp.max()), zone).isoformat(),
        "today": today.isoformat(),
        "slug_regex": args.slug_regex,
        "low_below": args.low_below,
        "high_from": args.high_from,
        "buy_fills": len(buys),
        "conditions": len(conditions),
        "resolution_rows": len(resolved),
        "activity_counts": pd.Series([r["type"] for r in raw]).value_counts().to_dict(),
    }
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    columns = [
        "period",
        "band",
        "resolved",
        "losses",
        "unresolved",
        "loss_rate",
        "mean_entry_price",
        "hold_roi",
        "hold_pnl",
        "days_majority_lost",
        "days_negative_hold_pnl",
    ]
    print(f"Wallet {args.wallet.lower()}  |  {first} through {today}  |  {args.timezone}")
    print(summary[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
