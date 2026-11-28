"""Backscatter distribution fits, bimodality tests, separability, and polarization analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

FloatArray = NDArray[np.float32]


@dataclass(frozen=True)
class ParametricFitResult:
    """Recovered distribution parameters for a backscatter sample."""

    n_samples: int
    mean_db: float
    std_db: float
    gamma_shape: float
    gamma_scale: float
    lognormal_mu: float
    lognormal_sigma: float
    k_alpha: float
    k_mu: float


def fit_gamma(linear_vals: NDArray[np.float64]) -> tuple[float, float]:
    """Fit 2-parameter Gamma(shape, scale) via MLE on positive linear values."""
    pos = linear_vals[np.isfinite(linear_vals) & (linear_vals > 0)]
    if pos.size < 4:
        return 1.0, 0.01
    shape, _, scale = stats.gamma.fit(pos, floc=0)
    return float(shape), float(scale)


def fit_lognormal(linear_vals: NDArray[np.float64]) -> tuple[float, float]:
    """Fit log-normal (mu, sigma) on natural log of positive linear values."""
    pos = linear_vals[np.isfinite(linear_vals) & (linear_vals > 0)]
    if pos.size < 4:
        return 0.0, 1.0
    lx = np.log(pos)
    return float(np.mean(lx)), float(np.std(lx, ddof=1))


def fit_k_distribution(
    linear_vals: NDArray[np.float64],
    looks: float = 4.4,
) -> tuple[float, float]:
    """Method-of-moments fit for K-distribution (alpha, mu) given speckle looks L."""
    pos = linear_vals[np.isfinite(linear_vals) & (linear_vals > 0)]
    if pos.size < 4:
        return 1.0, 0.01
    mu = float(np.mean(pos))
    var = float(np.var(pos))
    rel_var = var / max(mu * mu, 1e-12)
    # Var(X)/mu^2 = 1/L + 1/alpha + 1/(L*alpha) => (1 + 1/L)/alpha = rel_var - 1/L
    excess = max(rel_var - (1.0 / looks), 1e-4)
    alpha = (1.0 + 1.0 / looks) / excess
    return float(max(alpha, 1e-3)), mu


def _gcm_max_dev(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    """Max vertical deviation between ECDF y(x) and its Greatest Convex Minorant."""
    hull: list[int] = []
    for i in range(x.size):
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            slope1 = (y[i2] - y[i1]) / max(x[i2] - x[i1], 1e-12)
            slope2 = (y[i] - y[i2]) / max(x[i] - x[i2], 1e-12)
            if slope1 > slope2:
                hull.pop()
            else:
                break
        hull.append(i)
    gcm_y = np.interp(x, x[hull], y[hull])
    return float(np.max(y - gcm_y))


def _lcm_max_dev(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    """Max vertical deviation between ECDF y(x) and its Least Concave Majorant."""
    hull: list[int] = []
    for i in range(x.size):
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            slope1 = (y[i2] - y[i1]) / max(x[i2] - x[i1], 1e-12)
            slope2 = (y[i] - y[i2]) / max(x[i] - x[i2], 1e-12)
            if slope1 < slope2:
                hull.pop()
            else:
                break
        hull.append(i)
    lcm_y = np.interp(x, x[hull], y[hull])
    return float(np.max(lcm_y - y))


def _dip_statistic_1d(x_sorted: NDArray[np.float64]) -> float:
    """Compute Hartigan's dip statistic on a sorted 1D array using GCM/LCM."""
    n = x_sorted.size
    if n < 4:
        return 0.0
    x_min, x_max = float(x_sorted[0]), float(x_sorted[-1])
    if x_max <= x_min:
        return 0.0
    u = (x_sorted - x_min) / (x_max - x_min)
    ecdf = np.arange(1, n + 1, dtype=np.float64) / float(n)

    grid = np.linspace(0.0, 1.0, min(n, 160))
    interp_ecdf = np.interp(grid, u, ecdf)
    best_dip = 1.0
    for m_idx in range(2, grid.size - 2):
        d_left = _gcm_max_dev(grid[: m_idx + 1], interp_ecdf[: m_idx + 1])
        d_right = _lcm_max_dev(grid[m_idx:], interp_ecdf[m_idx:])
        best_dip = min(best_dip, max(d_left, d_right) * 0.5)
    return float(best_dip)


def hartigan_dip_test(
    values: NDArray[np.float64],
    *,
    n_boot: int = 200,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute Hartigan's dip statistic and uniform-null bootstrap p-value."""
    clean = np.sort(values[np.isfinite(values)].astype(np.float64))
    if clean.size < 8:
        return 0.0, 1.0
    if clean.size > 2000:
        idx = np.linspace(0, clean.size - 1, 2000, dtype=int)
        clean = clean[idx]
    dip_obs = _dip_statistic_1d(clean)
    rng = np.random.default_rng(seed)
    n = clean.size
    exceed = 0
    for _ in range(n_boot):
        u_sample = np.sort(rng.uniform(0.0, 1.0, size=n))
        if _dip_statistic_1d(u_sample) >= dip_obs:
            exceed += 1
    pval = float(exceed + 1) / float(n_boot + 1)
    return dip_obs, pval


def bhattacharyya_distance(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Compute Gaussian Bhattacharyya distance between two 1D samples."""
    ca = a[np.isfinite(a)]
    cb = b[np.isfinite(b)]
    if ca.size < 4 or cb.size < 4:
        return 0.0
    ma, va = float(np.mean(ca)), max(float(np.var(ca)), 1e-9)
    mb, vb = float(np.mean(cb)), max(float(np.var(cb)), 1e-9)
    term1 = 0.25 * np.log(0.25 * (va / vb + vb / va + 2.0))
    term2 = 0.25 * ((ma - mb) ** 2) / (va + vb)
    return float(term1 + term2)


def jeffries_matusita_distance(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Compute Jeffries-Matusita separability in [0, 2] from Bhattacharyya distance."""
    bd = bhattacharyya_distance(a, b)
    return float(2.0 * (1.0 - np.exp(-bd)))


def cohens_d_with_ci(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    *,
    n_boot: int = 200,
    seed: int = 42,
) -> tuple[float, tuple[float, float]]:
    """Compute Cohen's d effect size and bootstrap 95% CI."""
    ca = a[np.isfinite(a)]
    cb = b[np.isfinite(b)]
    if ca.size < 4 or cb.size < 4:
        return 0.0, (0.0, 0.0)

    def _d(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
        vx, vy = float(np.var(x, ddof=1)), float(np.var(y, ddof=1))
        pooled = np.sqrt(max(((x.size - 1) * vx + (y.size - 1) * vy) / (x.size + y.size - 2), 1e-9))
        return float((np.mean(x) - np.mean(y)) / pooled)

    d_obs = _d(ca, cb)
    rng = np.random.default_rng(seed)
    na, nb = min(ca.size, 1000), min(cb.size, 1000)
    boots = [
        _d(rng.choice(ca, size=na, replace=True), rng.choice(cb, size=nb, replace=True))
        for _ in range(n_boot)
    ]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return d_obs, (float(lo), float(hi))


def fit_class_distribution(
    db_vals: NDArray[np.float32],
    *,
    looks: float = 4.4,
) -> ParametricFitResult:
    """Fit Gamma, log-normal, and K-distribution to a class sample (input in dB)."""
    finite_db = db_vals[np.isfinite(db_vals)].astype(np.float64)
    lin = np.power(10.0, np.clip(finite_db, -60.0, 30.0) / 10.0)
    g_shape, g_scale = fit_gamma(lin)
    ln_mu, ln_sig = fit_lognormal(lin)
    k_alpha, k_mu = fit_k_distribution(lin, looks=looks)
    return ParametricFitResult(
        n_samples=int(finite_db.size),
        mean_db=round(float(np.mean(finite_db)), 4) if finite_db.size else 0.0,
        std_db=round(float(np.std(finite_db)), 4) if finite_db.size else 0.0,
        gamma_shape=round(g_shape, 4),
        gamma_scale=round(g_scale, 6),
        lognormal_mu=round(ln_mu, 4),
        lognormal_sigma=round(ln_sig, 4),
        k_alpha=round(k_alpha, 4),
        k_mu=round(k_mu, 6),
    )


def analyze_polarization_and_incidence(
    vv_db: FloatArray,
    vh_db: FloatArray,
    water_mask: NDArray[np.bool_],
    valid_mask: NDArray[np.bool_],
    incidence_deg: FloatArray | None = None,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate VV, VH, VH-VV (ratio dB), VV-VH (diff dB) separability and incidence slope."""
    w = valid_mask & water_mask
    nw = valid_mask & (~water_mask)

    channels: dict[str, NDArray[np.float64]] = {
        "VV": vv_db.astype(np.float64),
        "VH": vh_db.astype(np.float64),
        "VH_minus_VV": (vh_db - vv_db).astype(np.float64),
        "VV_minus_VH": (vv_db - vh_db).astype(np.float64),
    }

    sep: dict[str, dict[str, Any]] = {}
    for name, ch in channels.items():
        a = ch[w]
        b = ch[nw]
        bd = bhattacharyya_distance(a, b)
        jm = jeffries_matusita_distance(a, b)
        d_val, d_ci = cohens_d_with_ci(a, b, seed=seed)
        sep[name] = {
            "bhattacharyya": round(bd, 4),
            "jeffries_matusita": round(jm, 4),
            "cohens_d": round(d_val, 4),
            "cohens_d_ci95": [round(d_ci[0], 4), round(d_ci[1], 4)],
        }

    best_channel = max(sep.items(), key=lambda kv: kv[1]["jeffries_matusita"])[0]

    inc_slopes: dict[str, float] = {}
    if incidence_deg is not None:
        for cls_name, cls_mask in (("water", w), ("not_water", nw)):
            inc_vals = incidence_deg[cls_mask].astype(np.float64)
            vh_vals = vh_db[cls_mask].astype(np.float64)
            ok = np.isfinite(inc_vals) & np.isfinite(vh_vals)
            if np.count_nonzero(ok) >= 10 and np.std(inc_vals[ok]) > 1e-4:
                slope, _, _, _, _ = stats.linregress(inc_vals[ok], vh_vals[ok])
                inc_slopes[cls_name] = round(float(slope), 5)
            else:
                inc_slopes[cls_name] = 0.0

    return {
        "best_channel": best_channel,
        "channels": sep,
        "vh_incidence_slope_db_per_deg": inc_slopes,
    }
