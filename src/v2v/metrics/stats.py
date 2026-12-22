"""Interval estimates and paired tests."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import binomtest, norm


def wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float, float]:
    """Rate with Wilson score interval."""
    if n == 0:
        return math.nan, math.nan, math.nan
    z, p = norm.ppf(0.5 + level / 2), k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, max(0.0, mid - half), min(1.0, mid + half)


def mcnemar(a, b) -> tuple[int, int, float]:
    """Exact McNemar test on paired booleans: (only a, only b, two-sided p)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    return only_a, only_b, 1.0 if n == 0 else float(binomtest(only_a, n, 0.5).pvalue)


def bootstrap(x, stat=np.mean, n: int = 5000, seed: int = 0, level: float = 0.95) -> tuple[float, float, float]:
    """Percentile bootstrap over independent units (one row or one difference per seed)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return math.nan, math.nan, math.nan
    idx = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    boot = stat(x[idx], axis=1)
    lo, hi = np.quantile(boot, [(1 - level) / 2, (1 + level) / 2])
    return float(stat(x)), float(lo), float(hi)


def ratio_bootstrap(num, den, n: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Ratio of totals (e.g. crashes per km), resampling whole runs."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = np.random.default_rng(seed).integers(0, len(num), (n, len(num)))
    boot = num[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(num.sum() / den.sum()), float(lo), float(hi)


def holm(p) -> np.ndarray:
    """Holm-adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1.0)
    return out
