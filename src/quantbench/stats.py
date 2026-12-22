"""Paired statistics on per-question correctness: bootstrap intervals, McNemar's test, Holm."""

from __future__ import annotations

import numpy as np
from scipy.stats import binom


def accuracy(correct) -> float:
    return float(np.mean(np.asarray(correct, dtype=float)))


def bootstrap_ci(correct, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval for a mean of 0/1 outcomes."""
    x = np.asarray(correct, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def bootstrap_diff_ci(a, b, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Paired percentile bootstrap interval for mean(a) - mean(b), resampling questions."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return float(np.quantile(diffs, alpha / 2)), float(np.quantile(diffs, 1 - alpha / 2))


def discordant(a, b) -> tuple[int, int]:
    """(b01, b10): questions only b gets right, and questions only a gets right."""
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    return int(np.sum(~a & b)), int(np.sum(a & ~b))


def mcnemar_exact(a, b) -> float:
    """Two-sided exact McNemar p-value: a binomial test on the discordant pairs."""
    n01, n10 = discordant(a, b)
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return float(min(1.0, 2 * binom.cdf(k, n, 0.5)))


def holm(pvalues) -> list[float]:
    """Holm-Bonferroni adjusted p-values, returned in the input order."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted.tolist()


def agreement(pred_a, pred_b) -> float:
    """Share of questions on which two levels gave the same extracted answer."""
    a = list(pred_a)
    b = list(pred_b)
    return float(np.mean([x == y for x, y in zip(a, b)]))
