"""Train a small settlement-probability residual on BTC tick features."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from backend.research.strike_pairs import load_books
from backend.trading.data.tick_capture import MINUTE_MS, book_rows, capture_markets
from backend.trading.env.kalshi_15m_env import DOLLAR, FEE
from backend.trading.tick_replay import replay_orders

SLOW = ("minute_moneyness", "remaining_fraction")
FAST = (
    "live_vs_minute",
    "return_250ms",
    "return_1s",
    "return_5s",
    "return_since_book",
    "depth_skew",
)
GRID_MS = 250
LAST_TRADE_MS = 5000
MAX_AGE_MS = 2000
RIDGE = 0.10
DELAYS_MS = (100, 1000)


def _spot_at(spot, clocks):
    index = book_rows(spot, clocks, "recv", MAX_AGE_MS)
    mid = spot.mid.to_numpy()[index]
    return np.where(index >= 0, mid, np.nan)


def market_observations(market, book, spot):
    """Sample a fixed decision grid using packets received strictly before each timestamp."""
    first = max(market.open_ms, market.known_ms + 1)
    first = (first + GRID_MS - 1) // GRID_MS * GRID_MS
    clocks = np.arange(first, market.close_ms - LAST_TRADE_MS, GRID_MS, dtype=np.int64)
    indices = book_rows(book, clocks, "recv", MAX_AGE_MS)
    quotes = book.iloc[indices]
    yes, no = quotes.yes.to_numpy(), quotes.no.to_numpy()
    anchors = (_spot_at(spot, clocks // MINUTE_MS * MINUTE_MS), _spot_at(spot, clocks))
    before = [_spot_at(spot, clocks - past) for past in (250, 1000, 5000)]
    at_book = _spot_at(spot, quotes.recv.to_numpy())
    valid = (indices >= 0) & np.isfinite(yes) & np.isfinite(no)
    valid &= np.isfinite(np.column_stack((*anchors, *before, at_book))).all(axis=1)
    if not valid.any():
        return pd.DataFrame()

    minute, current = (np.log(a[valid]) for a in anchors)
    r250, r1s, r5s, old = (np.log(a[valid]) for a in (*before, at_book))
    clocks, yes, no = clocks[valid], yes[valid], no[valid]
    depth_yes = quotes.yes_bid_sz.to_numpy()[valid]
    depth_no = quotes.no_bid_sz.to_numpy()[valid]
    return pd.DataFrame(
        {
            "ticker": market.ticker,
            "open_ms": market.open_ms,
            "close_ms": market.close_ms,
            "decision_ms": clocks,
            "outcome": int(market.outcome),
            "yes_ask": yes,
            "no_ask": no,
            "midpoint": (yes + 1 - no) / 2,
            "minute_moneyness": (minute - np.log(market.strike)) * 10_000,
            "remaining_fraction": (market.close_ms - clocks) / (15 * MINUTE_MS),
            "live_vs_minute": (current - minute) * 10_000,
            "return_250ms": (current - r250) * 10_000,
            "return_1s": (current - r1s) * 10_000,
            "return_5s": (current - r5s) * 10_000,
            "return_since_book": (current - old) * 10_000,
            "depth_skew": (depth_yes - depth_no) / (depth_yes + depth_no),
        }
    )


def capture(metadata, quotes):
    markets = capture_markets(metadata)
    markets = markets[markets.asset.eq("BTC") & markets.outcome.notna()].sort_values("open_ms")
    books = {
        ticker: frame
        for ticker, frame in load_books([quotes], markets.ticker).groupby("ticker", sort=False)
    }
    spot = pd.read_parquet(
        quotes / "cb_ticker.parquet",
        columns=["bid", "ask", "recv", "ts"],
        filters=[("product", "=", "BTC-USD")],
    ).dropna()
    spot = spot[spot.ts.le(spot.recv) & spot.bid.gt(0) & spot.ask.ge(spot.bid)]
    spot = spot.sort_values(["recv", "ts"], kind="stable")
    spot = spot.loc[spot.ts.ge(spot.ts.cummax())].drop_duplicates("recv", keep="last")
    if spot.empty or not books:
        raise ValueError(f"No usable BTC spot tape or settled books under {quotes}")
    spot["mid"] = (spot.bid + spot.ask) / 2
    rows = [
        market_observations(m, books[m.ticker], spot)
        for m in markets.itertuples()
        if m.ticker in books
    ]
    observations = pd.concat(rows, ignore_index=True)
    if observations.empty:
        raise ValueError(f"No matched quote and spot snapshots under {quotes}")
    eastern = pd.to_datetime(observations.decision_ms, unit="ms", utc=True).dt.tz_convert(
        "America/New_York"
    )
    observations["in_session"] = (eastern.dt.weekday < 5) & eastern.dt.hour.between(8, 17)
    return observations, books


def _anchor(rows):
    return logit(rows.midpoint.to_numpy().clip(0.0001, 0.9999))


def design(rows, features, center, scale):
    x = ((rows[list(features)].to_numpy() - center) / scale).clip(-6, 6)
    return np.column_stack((np.ones(len(x)), x))


def fit_residual(rows, features):
    # Each contract contributes one outcome. Give it equal weight across its snapshots.
    spread = (rows.yes_ask + rows.no_ask - 1).clip(lower=0)
    fee = FEE / DOLLAR
    weights = fee / (fee + spread / 2)
    weights /= weights.groupby(rows.ticker).transform("sum")
    weights = weights.to_numpy() / rows.ticker.nunique()
    values = rows[list(features)].to_numpy()
    center = weights @ values
    scale = np.sqrt(weights @ (values - center) ** 2).clip(min=1e-8)
    x = design(rows, features, center, scale)
    anchor, outcome = _anchor(rows), rows.outcome.to_numpy()

    def objective(beta):
        z = anchor + x @ beta
        loss = weights @ (np.logaddexp(0, z) - outcome * z) + RIDGE / 2 * (beta @ beta)
        gradient = (weights * (expit(z) - outcome)) @ x + RIDGE * beta
        return loss, gradient

    fitted = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not fitted.success:
        raise RuntimeError(f"Tick residual fit failed: {fitted.message}")
    return {
        "features": list(features),
        "center": center.tolist(),
        "scale": scale.tolist(),
        "coefficients": fitted.x.tolist(),
    }


def predict(rows, model):
    x = design(rows, model["features"], np.asarray(model["center"]), np.asarray(model["scale"]))
    return expit(_anchor(rows) + x @ np.asarray(model["coefficients"]))


def edge(rows, probability):
    sides = np.column_stack((probability, 1 - probability))
    quotes = rows[["yes_ask", "no_ask"]].to_numpy()
    net = sides - quotes - FEE / DOLLAR
    best = net.argmax(axis=1)
    return net.max(axis=1), best


def trade_signals(rows, probability, cutoff):
    net, side = edge(rows, probability)
    price = np.where(side == 0, rows.yes_ask, rows.no_ask)
    payout = np.where(side == 0, rows.outcome, 1 - rows.outcome) * DOLLAR
    signals = rows[["ticker", "decision_ms", "close_ms"]].assign(
        side=side,
        decision_ask_ticks=np.rint(price * DOLLAR).astype(int),
        payout_ticks=payout,
        expected_net_edge=net,
    )
    return signals.loc[net > max(0, cutoff)].drop_duplicates("ticker", keep="first")


def split_laptop(rows):
    windows = rows[["open_ms", "close_ms"]].drop_duplicates().sort_values("open_ms")
    first_valid = windows.open_ms.iloc[2 * len(windows) // 3]
    return (
        rows[rows.close_ms.le(first_valid)],
        rows[rows.open_ms.ge(first_valid) & rows.in_session],
    )


def score(rows, probability):
    outcome = rows.outcome.to_numpy()
    p = probability.clip(1e-6, 1 - 1e-6)
    by_contract = (
        pd.DataFrame(
            {
                "ticker": rows.ticker,
                "brier": (p - outcome) ** 2,
                "log_loss": -outcome * np.log(p) - (1 - outcome) * np.log1p(-p),
            }
        )
        .groupby("ticker")[["brier", "log_loss"]]
        .mean()
    )
    return {"windows": len(by_contract), "snapshots": len(rows), **by_contract.mean().to_dict()}


def run(args):
    laptop, _ = capture(args.laptop, args.laptop)
    test, books = capture(args.test_metadata, args.test_quotes)
    if laptop.close_ms.max() > test.open_ms.min():
        raise ValueError("Train and test captures overlap")
    train, validation = split_laptop(laptop)
    holdout = test[test.in_session]
    if any(group.empty for group in (train, validation, holdout)):
        raise ValueError("Each chronological partition requires usable BTC observations")
    models = {
        "minute_context": fit_residual(train, SLOW),
        "tick_features": fit_residual(train, (*SLOW, *FAST)),
    }
    metrics, reports, ledgers, cutoffs = [], [], [], {}
    for period, rows in (("validation", validation), ("test_all", test), ("test_session", holdout)):
        metrics.append(
            {"model": "midpoint", "period": period, **score(rows, rows.midpoint.to_numpy())}
        )
        for name, model in models.items():
            p = predict(rows, model)
            metrics.append({"model": name, "period": period, **score(rows, p)})
            if period == "validation":
                best, _ = edge(rows, p)
                cutoffs[name] = float(np.quantile(best, 0.90))
            if period != "test_session":
                continue
            signals = trade_signals(rows, p, cutoffs[name])
            orders = replay_orders(signals, books, DELAYS_MS, MAX_AGE_MS)
            ledgers.append(orders.assign(model=name))
            for delay in DELAYS_MS:
                arm = orders.loc[orders.latency_ms.eq(delay)]
                fills = arm.status.eq("filled").sum()
                total = arm.net_ticks.sum() / DOLLAR
                reports.append(
                    {
                        "model": name,
                        "latency_ms": delay,
                        "validation_cutoff": max(0, cutoffs[name]),
                        "signals": len(arm),
                        "fills": fills,
                        "net_pnl_dollars": total,
                        "net_cents_per_signal": total * 100 / len(arm) if len(arm) else np.nan,
                    }
                )
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "train_windows": train.ticker.nunique(),
        "train_snapshots": len(train),
        "validation_windows": validation.ticker.nunique(),
        "validation_snapshots": len(validation),
        "test_windows": test.ticker.nunique(),
        "test_session_windows": holdout.ticker.nunique(),
        "grid_ms": GRID_MS,
        "ridge": RIDGE,
        "validation_cutoffs": cutoffs,
        "first_test_open_utc": str(pd.to_datetime(test.open_ms.min(), unit="ms", utc=True)),
        "last_training_close_utc": str(pd.to_datetime(train.close_ms.max(), unit="ms", utc=True)),
        "models": models,
    }
    (args.output / "models.json").write_text(json.dumps(metadata, indent=2) + "\n")
    metrics, reports = pd.DataFrame(metrics), pd.DataFrame(reports)
    metrics.to_csv(args.output / "pricing.csv", index=False)
    reports.to_csv(args.output / "execution.csv", index=False)
    pd.concat(ledgers, ignore_index=True).to_csv(args.output / "orders.csv", index=False)
    print(metrics.to_string(index=False), flush=True)
    print(reports.to_string(index=False), flush=True)
    print({key: val for key, val in metadata.items() if key != "models"}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("laptop", "test-metadata", "test-quotes", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
