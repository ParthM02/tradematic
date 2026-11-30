"""Estimate the economics of taking the other side of a Polymarket wallet's buys."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PRICE_PENALTIES = (0.01, 0.02, 0.03)


def replay(entries, fee_rate, stake, *, flat_fee=None):
    if entries.loc[entries.payout_per_share.notna(), "resolved_outcomes"].ne(2).any():
        raise ValueError("Opposite-outcome replay requires binary markets")
    entries = entries.copy()
    entries["inverse_payout"] = 1 - entries.payout_per_share
    entries["matched_complement"] = 1 - entries.entry_price
    entries["first_complement"] = 1 - entries.first_fill_price
    if not entries.first_complement.gt(0).all():
        raise ValueError("A first entry implies a zero-price opposite fill")
    # p(1-p) is symmetric, so the original fills give the exact fee basis
    # for their complements, even when a wallet buys at multiple prices.
    if flat_fee is None:
        matched_fee = fee_rate * entries.fee_basis_shares
        first_fee = fee_rate * entries.first_complement * (1 - entries.first_complement)
    else:
        matched_fee = flat_fee * entries.shares
        first_fee = flat_fee
    cash_per_share = entries.first_complement + first_fee
    result = []
    for sizing, shares, price, fee in (
        ("match_shares", entries.shares, entries.matched_complement, matched_fee),
        (
            "flat_stake_first",
            stake / cash_per_share,
            entries.first_complement,
            (stake / cash_per_share) * first_fee,
        ),
    ):
        gross_cost = shares * price
        proceeds = shares * entries.inverse_payout
        result.append(
            entries.assign(
                sizing=sizing,
                inverse_shares=shares,
                inverse_price=price,
                gross_cost=gross_cost,
                fee=fee,
                total_cost=gross_cost + fee,
                gross_pnl=proceeds - gross_cost,
                net_pnl=proceeds - gross_cost - fee,
            )
        )
    return pd.concat(result, ignore_index=True)


def summary(rows):
    resolved = rows.loc[rows.net_pnl.notna()]
    count = len(resolved)
    shares = resolved.inverse_shares.sum()
    paid = resolved.total_cost.sum()
    net = resolved.net_pnl.sum() if count else np.nan
    return {
        "resolved": count,
        "unresolved": len(rows) - count,
        "wins": int(resolved.inverse_payout.eq(1).sum()),
        "shares": shares,
        "cash_spent": paid,
        "gross_pnl": resolved.gross_pnl.sum() if count else np.nan,
        "fees": resolved.fee.sum(),
        "net_pnl": net,
        "roi": net / paid if paid else np.nan,
        "break_even_extra_cents_per_share": 100 * net / shares if shares else np.nan,
        **{
            f"net_at_extra_{round(extra * 100)}c": net - extra * shares for extra in PRICE_PENALTIES
        },
        "positive_days": int(resolved.groupby("day").net_pnl.sum().gt(0).sum()),
        "negative_days": int(resolved.groupby("day").net_pnl.sum().lt(0).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="wallet report directory")
    parser.add_argument("--output", required=True, type=Path)
    fees = parser.add_mutually_exclusive_group()
    fees.add_argument("--fee-rate", default=0.07, type=float)
    fees.add_argument("--flat-fee", type=float, help="opening fee in dollars per share")
    parser.add_argument(
        "--stake", default=1, type=float, help="flat cash per outcome entry, including fee"
    )
    args = parser.parse_args()
    if args.output.exists() or not np.isfinite(args.stake) or args.stake <= 0:
        parser.error("choose a new output directory and a positive finite stake")
    if not 0 <= args.fee_rate <= 1:
        parser.error("fee rate must be between zero and one")
    if args.flat_fee is not None and (not np.isfinite(args.flat_fee) or args.flat_fee < 0):
        parser.error("flat fee must be finite and nonnegative")
    meta = json.loads((args.input / "run.json").read_text())
    entries = pd.read_csv(args.input / "entries.csv", dtype={"token_id": str}, parse_dates=["day"])
    fields = {"fee_basis_shares", "first_fill_price", "resolved_outcomes"}
    if not fields.issubset(entries.columns):
        parser.error("rerun polymarket_wallet to include first fills and the per-fill fee basis")
    today, first = pd.Timestamp(meta["today"]), pd.Timestamp(meta["first_entry_date"])
    prior = entries.day.lt(today)
    periods = [("today", entries.day.eq(today)), ("prior", prior)]
    if (today - first).days > 7:
        periods.insert(1, ("prior_7d", prior & entries.day.ge(today - pd.Timedelta(days=7))))
    tape = replay(entries, args.fee_rate, args.stake, flat_fee=args.flat_fee)
    tape["period"] = np.where(tape.day.eq(today), "today", "prior")
    records = []
    for label, mask in periods:
        sample = tape.loc[tape.day.isin(entries.loc[mask, "day"])]
        for (band, sizing), group in sample.groupby(["band", "sizing"]):
            records.append({"period": label, "band": band, "sizing": sizing, **summary(group)})
    daily = [
        {"day": day, "band": band, "sizing": sizing, **summary(group)}
        for (day, band, sizing), group in tape.groupby(["day", "band", "sizing"])
    ]
    args.output.mkdir(parents=True)
    result = pd.DataFrame(records)
    result.to_csv(args.output / "summary.csv", index=False)
    pd.DataFrame(daily).to_csv(args.output / "daily.csv", index=False)
    tape.to_csv(args.output / "entries.csv", index=False)
    protocol = {
        "wallet_report": str(args.input),
        "as_of": meta["as_of"],
        "first_entry_date": meta["first_entry_date"],
        "taker_fee_rate": args.fee_rate if args.flat_fee is None else None,
        "flat_opening_fee_per_share": args.flat_fee,
        "flat_stake": args.stake,
    }
    (args.output / "run.json").write_text(json.dumps(protocol, indent=2) + "\n")
    fields = [
        "period",
        "band",
        "sizing",
        "resolved",
        "gross_pnl",
        "fees",
        "net_pnl",
        "roi",
        "break_even_extra_cents_per_share",
    ]
    print(result[fields].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
