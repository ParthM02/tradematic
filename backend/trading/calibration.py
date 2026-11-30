"""Proper scores and probability reliability by asset and time remaining."""

from pathlib import Path

import numpy as np
import pandas as pd

from backend.trading.data.minute import ASSETS, TIME_BUCKETS, time_bucket


def calibration_report(forecasts, labels, tau, output: Path, comparison_mask=None):
    scores, reliability = [], []
    cohorts = {"available": np.ones(labels.shape, bool)}
    if comparison_mask is not None:
        cohorts["same quotes"] = comparison_mask
    for cohort, cohort_mask in cohorts.items():
        for name, values in forecasts.items():
            for asset, symbol in enumerate(ASSETS):
                for group in (-1, *range(len(TIME_BUCKETS))):
                    selected = (
                        (time_bucket(tau) == group) if group >= 0 else np.ones(len(tau), bool)
                    )
                    selected &= np.isfinite(values[:, asset]) & cohort_mask[:, asset]
                    if not selected.any():
                        continue
                    p, y = values[selected, asset], labels[selected, asset]
                    bucket = TIME_BUCKETS[group] if group >= 0 else "all"
                    bins = np.minimum((p * 10).astype(int), 9)
                    ece = 0.0
                    for i in np.unique(bins):
                        mask = bins == i
                        mean, actual = p[mask].mean(), y[mask].mean()
                        ece += mask.mean() * abs(mean - actual)
                        reliability.append(
                            (cohort, name, symbol, bucket, i, mask.sum(), mean, actual)
                        )
                    clipped = np.clip(p.astype(float), 1e-7, 1 - 1e-7)
                    log_loss = -(y * np.log(clipped) + (1 - y) * np.log1p(-clipped)).mean()
                    scores.append(
                        (cohort, name, symbol, bucket, len(y), np.mean((p - y) ** 2), log_loss, ece)
                    )
    metrics = pd.DataFrame(
        scores,
        columns=["cohort", "model", "asset", "tau_bucket", "samples", "brier", "log_loss", "ece"],
    )
    curves = pd.DataFrame(
        reliability,
        columns=[
            "cohort",
            "model",
            "asset",
            "tau_bucket",
            "bin",
            "samples",
            "forecast",
            "observed",
        ],
    )
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "calibration.csv", index=False)
    curves.to_csv(output / "reliability.csv", index=False)
    cohort = "same quotes" if comparison_mask is not None else "available"
    _plot(curves[curves.cohort.eq(cohort)], output / "reliability.png")
    return metrics


def _plot(curves, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(10, 9), sharex=True, sharey=True, layout="constrained")
    for i, asset in enumerate(ASSETS):
        for j, bucket in enumerate(TIME_BUCKETS):
            ax = axes[i, j]
            ax.plot([0, 1], [0, 1], color="0.7", linestyle=":")
            subset = curves[(curves.asset == asset) & (curves.tau_bucket == bucket)]
            for label, group in subset.groupby("model"):
                ax.plot(group.forecast, group.observed, marker=".", label=label)
            ax.set_title(f"{asset} · {bucket}")
            ax.set(xlim=(0, 1), ylim=(0, 1))
    fig.supxlabel("Predicted YES probability")
    fig.supylabel("Observed YES frequency")
    axes[0, 0].legend(fontsize=7)
    fig.savefig(path, dpi=160)
    plt.close(fig)
