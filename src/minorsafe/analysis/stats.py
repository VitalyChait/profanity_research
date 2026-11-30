"""Clustered bootstrap confidence intervals, paired significance tests, and Holm-Bonferroni correction."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.stats import wilcoxon


def clustered_bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    clusters: Sequence[str] | None = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 13,
) -> tuple[float, float, float]:
    """Compute (mean, ci_low, ci_high) via clustered bootstrap over family/example IDs."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    fin = np.isfinite(arr)
    if not fin.any():
        return float("nan"), float("nan"), float("nan")
    if not fin.all():
        arr = arr[fin]
        if clusters is not None:
            clusters = [c for c, ok in zip(clusters, fin, strict=True) if ok]
    mean_val = float(np.mean(arr))
    if arr.size == 1:
        return mean_val, mean_val, mean_val

    rng = np.random.default_rng(seed)
    if clusters is None:
        idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
        boot_means = np.mean(arr[idx], axis=1)
    else:
        cl_arr = np.asarray(clusters)
        unique_cl, inverse = np.unique(cl_arr, return_inverse=True)
        n_cl = unique_cl.size
        if n_cl <= 1:
            return mean_val, mean_val, mean_val
        cl_sums = np.bincount(inverse, weights=arr, minlength=n_cl)
        cl_counts = np.bincount(inverse, minlength=n_cl)
        sampled = rng.integers(0, n_cl, size=(n_boot, n_cl))
        tot_sums = np.sum(cl_sums[sampled], axis=1)
        tot_counts = np.sum(cl_counts[sampled], axis=1)
        boot_means = tot_sums / np.maximum(tot_counts, 1)

    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return mean_val, lo, hi


def paired_significance_test(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    seed: int = 13,
    clusters: Sequence[str] | None = None,
    n_boot: int = 1000,
) -> dict[str, float]:
    """Paired Wilcoxon signed-rank & clustered bootstrap test on a common finite mask (S1, S9)."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Paired arrays must match shape, got {arr_a.shape} vs {arr_b.shape}")
    fin = np.isfinite(arr_a) & np.isfinite(arr_b)
    n_pairs = int(fin.sum())
    if n_pairs == 0:
        return {
            "diff_mean": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": float("nan"),
            "n_pairs": 0,
        }
    diffs = arr_a[fin] - arr_b[fin]
    cl = [c for c, ok in zip(clusters, fin, strict=True) if ok] if clusters is not None else None
    diff_mean, ci_lo, ci_hi = clustered_bootstrap_ci(diffs, clusters=cl, n_boot=n_boot, seed=seed)

    nonzero = diffs[np.abs(diffs) > 1e-12]
    if nonzero.size == 0:
        p_val = 1.0
    else:
        try:
            _, p_raw = wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided")
            p_val = float(p_raw) if np.isfinite(p_raw) else float("nan")
        except ValueError:
            p_val = float("nan")

    return {
        "diff_mean": diff_mean,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "p_value": p_val,
        "n_pairs": n_pairs,
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down multiple-testing correction."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def geometric_ppl_delta_pct(log_ratios) -> float:
    """Geometric-mean relative PPL change in % from per-row ``log(PPL / M0 PPL)`` values (NaNs ignored, E2)."""
    vals = [float(v) for v in log_ratios if v is not None and math.isfinite(float(v))]
    if not vals:
        return float("nan")
    return (math.exp(sum(vals) / len(vals)) - 1.0) * 100.0
