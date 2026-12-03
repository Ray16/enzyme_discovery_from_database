"""Paired statistical significance helpers for JCIM benchmark tables."""
from __future__ import annotations

import numpy as np
from scipy import stats


def mcnemar_pvalue(a_hits: np.ndarray, b_hits: np.ndarray) -> float:
    """Exact two-sided McNemar test p-value on paired binary outcomes."""
    a = np.asarray(a_hits, dtype=int)
    b = np.asarray(b_hits, dtype=int)
    if len(a) != len(b) or len(a) == 0:
        return float("nan")
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n = n01 + n10
    if n == 0:
        return 1.0
    return float(stats.binomtest(min(n01, n10), n=n, p=0.5, alternative="two-sided").pvalue)


def wilcoxon_pvalue(a_vals: np.ndarray, b_vals: np.ndarray) -> float:
    """Paired two-sided Wilcoxon signed-rank p-value (returns 1.0 if all diffs are 0)."""
    a = np.asarray(a_vals, dtype=float)
    b = np.asarray(b_vals, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) == 0:
        return 1.0
    try:
        return float(stats.wilcoxon(nz, alternative="two-sided").pvalue)
    except Exception:
        return float("nan")
