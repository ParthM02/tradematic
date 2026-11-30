"""Model settlement conditional on a posted bid being crossed within one minute."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .settlement_replay import (
    CHECKPOINTS,
    FEE,
    MAX_SPREAD,
    MINUTE,
    TICK_DELAY,
    attach_recorded_books,
    attach_recorded_results,
    checkpoints,
    history_panel,
    recorded_markets,
    spot_feature,
    tick_bars,
)

OFFSETS = (0.02, 0.05)
MARGINS = (0.02, 0.05)
FIT_END = pd.Timestamp("2026-06-01", tz="UTC").value // 1_000_000
TEST_START = pd.Timestamp("2026-07-01", tz="UTC").value // 1_000_000
AUGUST = pd.Timestamp("2026-08-15", tz="UTC").value // 1_000_000


def order_states(rows, offset, tick=False):
    universe = rows.loc[
        rows.spread.le(MAX_SPREAD + 1e-9) & rows.spot_z.notna() & rows.midpoint.between(0.05, 0.95)
    ].copy()
    if tick:
        universe = universe.loc[universe.known_ms.lt(universe.decision_ms)]
    sides = []
    for side, sign, opp in (("yes", 1, "no"), ("no", -1, "yes")):
        side_ask = universe[side + "_ask"]
        bid = 1 - universe[opp + "_ask"]
        # Down-round a buy to the next whole cent. Smaller-priced increments are
        # possible on some markets, but the same cent rule works on both archives.
        limit = np.floor((bid - offset + 1e-9) * 100) / 100
        x = universe[
            ["ticker", "asset", "decision_ms", "close_ms", "minutes_left", "result"]
        ].copy()
        x["side"] = side
        x["limit"] = limit
        x["book"] = sign * logit(universe.midpoint)
        x["spot"] = sign * universe.spot_z
        x["width"] = side_ask - bid
        x["win"] = universe.result.map({side: 1.0, opp: 0.0})
        if not tick:
            after = universe[side + "_ask_delayed"]
            x["endpoint_fill"] = after.lt(limit - 1e-9)
        sides.append(x.loc[limit.ge(0.01)])
    return pd.concat(sides, ignore_index=True)


def design(x):
    book = x.book.clip(-4, 4)
    spot = x.spot.clip(-4, 4)
    cols = {
        "book": book,
        "spot": spot,
        "spread": x.width,
        "five": x.minutes_left.eq(5),
        "two": x.minutes_left.eq(2),
        "book_five": book * x.minutes_left.eq(5),
        "book_two": book * x.minutes_left.eq(2),
        "spot_five": spot * x.minutes_left.eq(5),
        "spot_two": spot * x.minutes_left.eq(2),
        "book_curve": book * book.abs(),
        "spot_curve": spot * spot.abs(),
        "above_half": book.clip(lower=0),
    }
    return pd.DataFrame(cols, index=x.index)


def choose(x, margin):
    qualified = x.loc[x.edge.ge(margin)]
    return (
        qualified.sort_values(["decision_ms", "edge", "side"], ascending=[True, False, True])
        .drop_duplicates("ticker")
        .copy()
    )


def tick_inputs(mdir, book_dir, minutes_left=CHECKPOINTS):
    m = recorded_markets(mdir)
    rows = checkpoints(m, minutes_left)
    bars = pd.read_parquet(mdir / "cb_ticker.parquet", columns=["product", "ts", "recv", "price"])
    rows["spot_z"] = np.nan
    for asset, g in rows.groupby("asset"):
        b = tick_bars(bars.loc[bars["product"].eq(f"{asset}-USD")])
        if len(b):
            rows.loc[g.index, "spot_z"] = spot_feature(g, b)
    return attach_recorded_results(attach_recorded_books(rows, book_dir), mdir)


def crossing(stamp, asks, arrival, end, limit):
    # Source-time quotes with one displayed contract strictly inside our bid.
    # An as-of quote still live at arrival can also cross the order.
    i = np.searchsorted(stamp, arrival, side="right") - 1
    j = np.searchsorted(stamp, end, side="left")
    resting = i >= 0 and arrival - stamp[i] <= 1000 and asks[i] < limit - 1e-9
    hit = np.flatnonzero(asks[i + 1 : j] < limit - 1e-9)
    when = arrival if resting else stamp[i + 1 + hit[0]] if len(hit) else np.nan
    endpoint = j > 0 and end - stamp[j - 1] <= 1000 and asks[j - 1] < limit - 1e-9
    return when, endpoint


def tick_fills(entries, book_dir):
    entries = entries.copy()
    entries["first_cross_ms"] = np.nan
    entries["endpoint_fill"] = False
    if not len(entries):
        return entries.assign(cross_fill=False)
    books = pd.read_parquet(
        book_dir / "wb_quote.parquet",
        columns=["symbol", "ts", "recv", "no_bid", "no_bid_sz", "yes_bid", "yes_bid_sz"],
        filters=[("symbol", "in", entries.ticker.tolist())],
    )
    by_ticker = dict(tuple(books.groupby("symbol")))
    for row in entries.itertuples():
        b = by_ticker.get(row.ticker)
        if b is None:
            continue
        b = b.loc[b.ts.le(b.recv)].sort_values(["recv", "ts"], kind="stable")
        b = b.loc[b.ts.ge(b.ts.cummax())].drop_duplicates("ts", keep="last")
        field = ("no" if row.side == "yes" else "yes") + "_bid"
        opp = 1 - b[field]
        valid = (
            b[field + "_sz"].ge(1)
            & opp.between(0, 1, inclusive="neither")
            & ~b.no_bid.add(b.yes_bid).gt(1 + 1e-9)
        )
        stamp = b.ts.to_numpy()
        when, endpoint = crossing(
            stamp,
            opp.where(valid).to_numpy(),
            row.decision_ms + TICK_DELAY,
            row.decision_ms + MINUTE,
            row.limit,
        )
        entries.loc[row.Index, ["first_cross_ms", "endpoint_fill"]] = [when, endpoint]
    return entries.assign(cross_fill=entries.first_cross_ms.notna())


def score(rows, source, fill_column):
    entries = rows.copy()
    entries["source"] = source
    entries["execution"] = fill_column
    entries["fill"] = entries[fill_column].astype(bool)
    entries["net_pnl"] = (entries.win - entries.limit - FEE).where(entries.fill)
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, action="append", required=True)
    parser.add_argument("--recording", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("select a new output directory")
    panel = history_panel(args.history)
    models, states, records = {}, {}, []
    for offset in OFFSETS:
        x = order_states(panel, offset)
        train = x.loc[x.close_ms.lt(FIT_END) & x.endpoint_fill & x.win.notna()]
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500))
        model.fit(design(train), train.win)
        models[offset] = model
        x["edge"] = model.predict_proba(design(x))[:, 1] - x.limit - FEE
        states[offset] = x
        val = x.loc[x.decision_ms.ge(FIT_END) & x.close_ms.lt(TEST_START)]
        for margin in MARGINS:
            actions = score(choose(val, margin), "June validation", "endpoint_fill")
            records.append(
                {
                    "offset": offset,
                    "margin": margin,
                    "attempts": len(actions),
                    "fills": int(actions.net_pnl.count()),
                    "net": float(actions.net_pnl.sum()),
                }
            )
    # Fixed selection rule: maximum June net dollars per whole opportunity universe,
    # with at least 50 scored fills. The zero-trade benchmark earns zero dollars.
    eligible = [r for r in records if r["fills"] >= 50]
    if not eligible:
        print(pd.DataFrame(records).to_string(index=False), flush=True)
        args.output.mkdir(parents=True)
        pd.DataFrame(records).to_csv(args.output / "selection.csv", index=False)
        (args.output / "policy.json").write_text(
            json.dumps(
                {"action": "abstain", "reason": "No candidate had 50 scored June fills."}, indent=2
            )
            + "\n"
        )
        return
    best = max(eligible, key=lambda r: r["net"])
    offset, margin = best["offset"], best["margin"]
    x = states[offset]
    parts = []
    for label, mask in (
        ("June validation", x.decision_ms.ge(FIT_END) & x.close_ms.lt(TEST_START)),
        ("July to Aug 14", x.decision_ms.ge(TEST_START) & x.close_ms.lt(AUGUST)),
        ("Aug 15 to Sep 12", x.decision_ms.ge(AUGUST)),
    ):
        parts.append(score(choose(x.loc[mask], margin), label, "endpoint_fill"))
    for root in args.recording:
        book = root.with_name("parquet_shock") if root.name == "parquet_hourly" else root
        s = order_states(tick_inputs(root, book), offset, tick=True)
        s["edge"] = models[offset].predict_proba(design(s))[:, 1] - s.limit - FEE
        trades = tick_fills(choose(s, margin), book)
        for col in ("cross_fill", "endpoint_fill"):
            parts.append(score(trades, root.parent.name, col))
    result = pd.concat(parts, ignore_index=True)
    args.output.mkdir(parents=True)
    result.to_parquet(args.output / "decisions.parquet", index=False)
    pd.DataFrame(records).to_csv(args.output / "selection.csv", index=False)
    (args.output / "policy.json").write_text(
        json.dumps(dict(**best, beats_validation_cash=best["net"] > 0), indent=2) + "\n"
    )
    print(pd.DataFrame(records).to_string(index=False))
    print(
        result.groupby(["source", "execution"])
        .net_pnl.agg(["size", "count", "sum", "mean"])
        .to_string()
    )


if __name__ == "__main__":
    main()
