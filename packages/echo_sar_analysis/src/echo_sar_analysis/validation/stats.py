"""Scene-level bootstrap CIs, paired Wilcoxon tests, and Holm-Bonferroni correction."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import wilcoxon


def scene_bootstrap_ci(
    scene_values: ArrayLike,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, tuple[float, float]]:
    """Compute scene-level mean and bootstrap (1 - alpha) CI without pixel pooling."""
    arr = np.asarray(scene_values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0, (0.0, 0.0)
    mean_val = float(np.mean(arr))
    if arr.size == 1:
        return mean_val, (mean_val, mean_val)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot_means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return round(mean_val, 6), (round(float(lo), 6), round(float(hi), 6))


def paired_wilcoxon(
    a: ArrayLike,
    b: ArrayLike,
) -> dict[str, float]:
    """Two-sided paired Wilcoxon signed-rank test + rank-biserial effect size."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    diff = xa - xb
    nz = diff[diff != 0.0]
    if nz.size == 0:
        return {"statistic": 0.0, "p_value": 1.0, "rank_biserial_r": 0.0}

    res = wilcoxon(xa, xb, zero_method="wilcox", alternative="two-sided")
    stat = float(res.statistic)
    pval = float(res.pvalue)
    n = float(nz.size)
    total_rank_sum = n * (n + 1.0) / 2.0
    # Matched-pairs rank-biserial correlation in [-1, 1]
    ranks = np.argsort(np.argsort(np.abs(nz))) + 1.0
    w_plus = float(np.sum(ranks[nz > 0.0]))
    w_minus = float(np.sum(ranks[nz < 0.0]))
    r_rb = (w_plus - w_minus) / total_rank_sum
    return {
        "statistic": round(stat, 4),
        "p_value": round(pval, 6),
        "rank_biserial_r": round(r_rb, 4),
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down multiple-comparison p-value adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        adj = p_values[int(orig_idx)] * float(m - rank)
        running_max = max(running_max, adj)
        adjusted[int(orig_idx)] = min(running_max, 1.0)
    return [round(float(x), 6) for x in adjusted]
