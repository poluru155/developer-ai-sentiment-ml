"""Metrics, calibration, uncertainty and model-comparison statistics."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """ECE with equal-count (quantile) bins: robust when predictions bunch up near one value.

    Weighted mean of |observed rate - mean prediction| over bins. Lower is better; 0 is perfect calibration.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    err = sum(len(b) * abs(y[b].mean() - p[b].mean()) for b in bins if len(b))
    return float(err / len(y))


def calibration_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict[str, np.ndarray]:
    """Mean prediction and observed rate per equal-count bin, for a reliability diagram."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    bins = np.array_split(np.argsort(p), n_bins)
    return {
        "mean_pred": np.array([p[b].mean() for b in bins]),
        "observed": np.array([y[b].mean() for b in bins]),
        "count": np.array([len(b) for b in bins]),
    }


def binary_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Discrimination (AUC, PR-AUC), probability quality (log loss, Brier, ECE) and threshold metrics."""
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    pred = (p >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred)),
    }


def ordinal_metrics(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> dict[str, float]:
    """Metrics for a 5-level ordinal target from class probabilities.

    Uses the expected level for MAE and the arg-max level for accuracy / quadratic weighted kappa, which rewards
    near-misses (predicting 4 when the answer is 5) more than far misses.
    """
    classes = np.asarray(classes)
    expected = proba @ classes
    argmax = classes[np.argmax(proba, axis=1)]
    return {
        "qwk": float(cohen_kappa_score(y_true, argmax, weights="quadratic")),
        "mae": float(mean_absolute_error(y_true, expected)),
        "accuracy": float(accuracy_score(y_true, argmax)),
        "macro_f1": float(f1_score(y_true, argmax, average="macro")),
    }


def bootstrap_ci(
    metric: Callable[[np.ndarray, np.ndarray], float],
    y: np.ndarray,
    p: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI for any metric(y, p). Returns (estimate, lo, hi)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    p = np.asarray(p)
    n = len(y)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        draws.append(metric(y[idx], p[idx]))
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(metric(y, p)), float(lo), float(hi)


def corrected_resampled_ttest(diffs: np.ndarray, n_train: int, n_test: int) -> tuple[float, float]:
    """Nadeau & Bengio (2003) corrected resampled t-test on per-fold score differences.

    Folds of a repeated CV are not independent (their training sets overlap), so the ordinary paired t-test
    understates the variance and finds "significant" gaps that are noise. The correction inflates the variance
    by (1/k + n_test/n_train). Returns (t statistic, two-sided p-value).
    """
    diffs = np.asarray(diffs, dtype=float)
    k = len(diffs)
    var = diffs.var(ddof=1)
    if var == 0:
        # No fold-to-fold variation: a non-zero mean difference is perfectly consistent (infinite t, p = 0),
        # and an exactly-zero difference is no evidence at all (t = 0, p = 1).
        return (float("inf"), 0.0) if diffs.mean() != 0 else (0.0, 1.0)
    t = diffs.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    return float(t), float(2 * stats.t.sf(abs(t), df=k - 1))


def holm_adjust(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjustment for multiple comparisons (controls family-wise error)."""
    order = np.argsort(pvals)
    m = len(pvals)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()
