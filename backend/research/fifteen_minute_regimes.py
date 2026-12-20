"""Compare k-means and FAISS e-means on 15-minute Kalshi settlement forecasts.

    uv run --with faiss-cpu==1.16.1 python -m backend.research.fifteen_minute_regimes \\
        --snapshot SNAPSHOT_DIR --output OUTPUT_DIR
"""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy.spatial.distance import cdist
from scipy.special import logit
from sklearn.cluster import KMeans, kmeans_plusplus
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from backend.recorder.records import hour_files, iter_records

from .last_minute_replay import SECOND, second_mids
from .settlement_replay import MAX_BOOK_AGE, MAX_SPOT_AGE, MINUTE, checkpoints, quote_columns

MINUTES_LEFT = 5
WARMUP_DAYS = 7
SEED = 42
CLUSTERS = 3
TIMING_REPEATS = 7
BASE = ["book_logit", "spot_z"]
CONTEXT = ["vol_ratio", "path_efficiency", "crossing_rate", "spread", "abs_imbalance"]
RAW = [*BASE, "imbalance", *CONTEXT]
METHODS = ("kmeans", "emeans")
MODELS = ("midpoint", "spot_and_book", "raw_features", *METHODS)


def settlement_records(snapshot):
    records = [
        (record["data"]["ticker"], record["data"]["result"], record["recv_ns"] // 1_000_000)
        for path in hour_files(snapshot, "settlements")
        for record in iter_records(path)
        if record["type"] == "settlement" and record["data"].get("result") in ("yes", "no")
    ]
    if not records:
        raise ValueError(f"No timestamped settlement records in {snapshot}")
    frame = pd.DataFrame(records, columns=["ticker", "result", "settlement_ms"])
    if frame.groupby("ticker").result.nunique().gt(1).any():
        raise ValueError("Conflicting official settlements in recording")
    return frame.sort_values("settlement_ms").drop_duplicates("ticker")


def contract_books(rows, path):
    columns = ["symbol", "recv", "yes_bid", "no_bid", "yes_bid_sz", "no_bid_sz"]
    window = 15 * MINUTE
    offset = window - MINUTES_LEFT * MINUTE
    snapshots = []
    for batch in ds.dataset(path, format="parquet").to_batches(columns=columns):
        quotes = batch.to_pandas()
        age = (offset - quotes.recv) % window
        snapshots.append(quotes.loc[age.between(1, MAX_BOOK_AGE) & quotes.symbol.isin(rows.ticker)])
    quotes = pd.concat(snapshots, ignore_index=True).rename(columns={"symbol": "ticker"})
    # A one-sided update supersedes an earlier two-sided book.
    selected = pd.merge_asof(
        rows.sort_values("decision_ms"),
        quotes.sort_values("recv", kind="stable"),
        left_on="decision_ms",
        right_on="recv",
        by="ticker",
        tolerance=MAX_BOOK_AGE,
        allow_exact_matches=False,
    )
    selected = quote_columns(selected.assign(yes_ask=1 - selected.no_bid))
    selected["midpoint"] = (selected.yes_ask + selected.yes_bid) / 2
    selected["book_logit"] = logit(selected.midpoint.clip(0.005, 0.995))
    selected["spread"] = (selected.yes_ask - selected.yes_bid).clip(lower=0)
    depth = selected.yes_bid_sz + selected.no_bid_sz
    valid_depth = selected.yes_bid_sz.gt(0) & selected.no_bid_sz.gt(0)
    selected["imbalance"] = (selected.yes_bid_sz - selected.no_bid_sz) / depth.where(valid_depth)
    return selected.assign(abs_imbalance=selected.imbalance.abs())


def spot_context(rows, mids):
    now = rows.decision_ms
    anchor = mids.rolling(60, min_periods=45).mean().reindex(rows.open_ms).to_numpy()
    log_mid = np.log(mids)
    returns = log_mid.diff()
    variance = returns.pow(2)
    fast_var = variance.rolling(120, min_periods=90).mean().reindex(now).to_numpy()
    slow_var = variance.rolling(900, min_periods=675).mean().reindex(now).to_numpy()
    remaining_seconds = (MINUTES_LEFT - 2 / 3) * MINUTE / SECOND
    clocks = now.to_numpy()[:, None] - SECOND * np.arange(120, -1, -1)
    path = log_mid.reindex(clocks.ravel()).to_numpy().reshape(clocks.shape)
    step = np.diff(path, axis=1)
    observed = np.isfinite(step).sum(axis=1)
    travel = np.nansum(np.abs(step), axis=1)
    distance = path - np.log(anchor[:, None])
    crossings = (distance[:, 1:] * distance[:, :-1] < 0).sum(axis=1)
    return rows.assign(
        spot_z=np.clip(distance[:, -1] / np.sqrt(slow_var * remaining_seconds + 1e-12), -6, 6),
        vol_ratio=np.sqrt(fast_var / np.maximum(slow_var, 1e-14)),
        path_efficiency=np.where(
            observed >= 90,
            np.clip(np.abs(path[:, -1] - path[:, 0]) / (travel + 1e-12), 0, 1),
            np.nan,
        ),
        crossing_rate=np.where(observed >= 90, crossings / np.maximum(observed, 1), np.nan),
    )


def recording_panel(snapshot):
    directory = snapshot / "parquet"
    markets = pd.read_parquet(directory / "markets.parquet")
    markets = markets.sort_values("recv", kind="stable").drop_duplicates("ticker")
    rows = checkpoints(markets.rename(columns={"recv": "known_ms"}), (MINUTES_LEFT,))
    rows = rows.loc[rows.known_ms.lt(rows.decision_ms)]
    rows = contract_books(rows, directory / "wb_quote.parquet")
    spot = []
    for asset, group in rows.groupby("asset"):
        ticks = pd.read_parquet(
            directory / "cb_ticker.parquet",
            columns=["ts", "recv", "bid", "ask"],
            filters=[("product", "==", f"{asset}-USD")],
        )
        spot.append(spot_context(group, second_mids(ticks, max_age_ms=MAX_SPOT_AGE)))
    rows = pd.concat(spot, ignore_index=True)
    rows = rows.merge(settlement_records(snapshot), on="ticker", how="left", validate="one_to_one")
    if rows.settlement_ms.lt(rows.close_ms).any():
        raise ValueError("Recorded settlement precedes contract close")
    rows["day"] = pd.to_datetime(rows.decision_ms, unit="ms", utc=True).dt.floor("D")
    return rows.sort_values(["decision_ms", "ticker"], ignore_index=True)


def forecast(train_x, target, test_x):
    model = make_pipeline(StandardScaler(), LogisticRegression())
    return model.fit(train_x, target).predict_proba(test_x)[:, 1]


def centroid_design(rows, distances):
    return np.column_stack([rows[RAW], distances, distances * rows.spot_z.to_numpy()[:, None]])


def fit_centroids(method, x, initial, em_class):
    if method == "kmeans":
        return (
            KMeans(n_clusters=CLUSTERS, init=initial, n_init=1, random_state=SEED)
            .fit(x)
            .cluster_centers_
        )
    model = em_class(x.shape[1], CLUSTERS, nepochs=5, seed=SEED)
    centroids, _ = model.train(x, init_centroids=initial.copy())
    return centroids


def daily_forecasts(rows, em_class):
    scored, fits = [], []
    eligible = rows.loc[rows.result.notna() & np.isfinite(rows[RAW]).all(axis=1)]
    first_test_day = rows.day.min() + pd.Timedelta(days=WARMUP_DAYS)
    for day, test in eligible.loc[eligible.day.ge(first_test_day)].groupby("day"):
        cutoff = day.value // 1_000_000
        train = eligible.loc[eligible.day.lt(day) & eligible.settlement_ms.lt(cutoff)]
        if train.result.nunique() != 2 or len(train) < CLUSTERS:
            raise ValueError(f"Insufficient prior training examples for {day.date()}")
        target = train.result.eq("yes")
        result = test[["day", "ticker", "asset", "decision_ms", "result", "midpoint"]].copy()
        result["spot_and_book"] = forecast(train[BASE], target, test[BASE])
        result["raw_features"] = forecast(train[RAW], target, test[RAW])
        scaler = StandardScaler().fit(train[CONTEXT])
        x_train = scaler.transform(train[CONTEXT]).astype("float32", order="C")
        x_test = scaler.transform(test[CONTEXT]).astype("float32", order="C")
        initial, _ = kmeans_plusplus(x_train, CLUSTERS, random_state=SEED)
        for method in METHODS:
            centers = fit_centroids(method, x_train, initial, em_class)
            elapsed = []
            for _ in range(TIMING_REPEATS):
                start = perf_counter()
                fit_centroids(method, x_train, initial, em_class)
                elapsed.append((perf_counter() - start) * 1_000)
            train_dist = cdist(x_train, centers)
            test_dist = cdist(x_test, centers)
            result[method] = forecast(
                centroid_design(train, train_dist), target, centroid_design(test, test_dist)
            )
            fits.append(
                {
                    "day": day,
                    "method": method,
                    "train_contracts": len(train),
                    "test_contracts": len(test),
                    "fit_ms": np.median(elapsed),
                    "train_centroid_mse": np.mean(train_dist.min(axis=1) ** 2),
                    "test_centroid_mse": np.mean(test_dist.min(axis=1) ** 2),
                }
            )
        scored.append(result)
    if not scored:
        raise ValueError("No matched held-out contracts after the warm-up period")
    return pd.concat(scored, ignore_index=True), pd.DataFrame(fits)


def metrics(scores):
    summary = []
    for segment, rows in (
        ("all", scores),
        ("40_to_60_cent_midpoint", scores[scores.midpoint.between(0.4 - 1e-9, 0.6 + 1e-9)]),
    ):
        outcome = rows.result.eq("yes").to_numpy()
        probabilities = rows[list(MODELS)].to_numpy()
        calls = np.sign(probabilities - 0.5)
        correct = (calls * (2 * outcome[:, None] - 1) + 1) / 2
        for index, model in enumerate(MODELS):
            gain = correct[:, index] - correct[:, MODELS.index("raw_features")]
            summary.append(
                {
                    "segment": segment,
                    "model": model,
                    "contracts": len(rows),
                    "accuracy": correct[:, index].mean() if len(rows) else np.nan,
                    "brier": ((probabilities[:, index] - outcome) ** 2).mean()
                    if len(rows)
                    else np.nan,
                    "improved_calls_vs_raw": int((gain > 0).sum()),
                    "worsened_calls_vs_raw": int((gain < 0).sum()),
                }
            )
    return pd.DataFrame(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")

    import faiss
    from faiss.contrib.e_means import NumpyEmeans

    rows = recording_panel(args.snapshot)
    with threadpool_limits(limits=1):
        faiss.omp_set_num_threads(1)
        scores, fits = daily_forecasts(rows, NumpyEmeans)
    summary = metrics(scores)
    daily = pd.concat([metrics(group).assign(day=day) for day, group in scores.groupby("day")])
    coverage = rows.assign(matched=rows.result.notna() & np.isfinite(rows[RAW]).all(axis=1))
    coverage = coverage.groupby(["day", "asset"]).agg(
        known_contracts=("ticker", "size"), matched=("matched", "sum")
    )

    args.output.mkdir(parents=True)
    scores.to_parquet(args.output / "forecasts.parquet", index=False)
    summary.to_csv(args.output / "metrics.csv", index=False)
    daily.to_csv(args.output / "daily_metrics.csv", index=False)
    fits.to_csv(args.output / "centroids.csv", index=False)
    coverage.to_csv(args.output / "coverage.csv")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
