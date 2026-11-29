"""M10 v2 statistical suite: event bootstrap, variogram-justified spatial block bootstrap,
random-intercept mixed-effects model, Bayesian signed-rank, Holm-Wilcoxon, and power analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import optimize, stats

from echo_sar_analysis.validation.stats import holm_bonferroni, paired_wilcoxon

BoolArray = NDArray[np.bool_]
FloatArray = NDArray[np.float64]


def event_bootstrap_ci(
    event_values: NDArray[np.floating[Any]],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, tuple[float, float]]:
    """Bootstrap 95% CI with EVENT as the resampling unit (ignoring NaNs)."""
    vals = np.asarray(event_values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan"), (float("nan"), float("nan"))
    mean_val = float(np.mean(vals))
    if vals.size == 1:
        return mean_val, (mean_val, mean_val)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, vals.size, size=(n_boot, vals.size))
    boot_means = np.mean(vals[idx], axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return mean_val, (lo, hi)


def estimate_variogram_range_px(
    field: NDArray[np.floating[Any]],
    valid_mask: BoolArray | None = None,
    *,
    max_lag_px: int = 96,
    bin_width_px: int = 4,
    n_pairs: int = 6000,
    seed: int = 42,
) -> dict[str, Any]:
    """Estimate empirical semivariogram range (pixels) to justify spatial block size."""
    arr = np.asarray(field, dtype=np.float64)
    valid = np.isfinite(arr) if valid_mask is None else (valid_mask & np.isfinite(arr))
    ys, xs = np.nonzero(valid)
    if ys.size < 50:
        return {"range_px": 32, "sill": 0.0, "lags": [], "semivariance": []}

    rng = np.random.default_rng(seed)
    i1 = rng.integers(0, ys.size, size=n_pairs)
    i2 = rng.integers(0, ys.size, size=n_pairs)
    dy = ys[i1] - ys[i2]
    dx = xs[i1] - xs[i2]
    dist = np.hypot(dy, dx)
    diff_sq = 0.5 * (arr[ys[i1], xs[i1]] - arr[ys[i2], xs[i2]]) ** 2

    lags: list[float] = []
    semivar: list[float] = []
    for d0 in range(0, max_lag_px, bin_width_px):
        d1 = d0 + bin_width_px
        m = (dist > d0) & (dist <= d1)
        if np.count_nonzero(m) >= 10:
            lags.append(0.5 * (d0 + d1))
            semivar.append(float(np.mean(diff_sq[m])))

    if not semivar:
        return {"range_px": 32, "sill": 0.0, "lags": [], "semivariance": []}

    sill = float(np.quantile(semivar[-max(1, len(semivar) // 3) :], 0.5))
    target = 0.95 * sill
    range_px = int(lags[-1])
    for lag, g in zip(lags, semivar, strict=True):
        if g >= target and sill > 0:
            range_px = int(round(lag))
            break
    # Clamp block size to practical 2D tiling range [16, 128] px
    block_size_px = max(16, min(128, range_px))
    return {
        "range_px": block_size_px,
        "raw_range_px": range_px,
        "sill": round(sill, 6),
        "lags": [round(x, 2) for x in lags],
        "semivariance": [round(x, 6) for x in semivar],
    }


def spatial_block_bootstrap_ci(
    pred: BoolArray,
    truth: BoolArray,
    valid: BoolArray,
    *,
    block_size_px: int = 32,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, tuple[float, float]]:
    """Non-overlapping 2D spatial block bootstrap 95% CI for pixel-level IoU."""
    h, w = pred.shape
    tp_blocks: list[float] = []
    fp_blocks: list[float] = []
    fn_blocks: list[float] = []

    for y0 in range(0, h, block_size_px):
        y1 = min(h, y0 + block_size_px)
        for x0 in range(0, w, block_size_px):
            x1 = min(w, x0 + block_size_px)
            v = valid[y0:y1, x0:x1]
            if not np.any(v):
                continue
            p = pred[y0:y1, x0:x1] & v
            t = truth[y0:y1, x0:x1] & v
            tp_blocks.append(float(np.count_nonzero(p & t)))
            fp_blocks.append(float(np.count_nonzero(p & (~t))))
            fn_blocks.append(float(np.count_nonzero((~p) & t)))

    if not tp_blocks:
        return float("nan"), (float("nan"), float("nan"))

    tp_arr = np.asarray(tp_blocks, dtype=np.float64)
    fp_arr = np.asarray(fp_blocks, dtype=np.float64)
    fn_arr = np.asarray(fn_blocks, dtype=np.float64)

    denom_obs = float(np.sum(tp_arr) + np.sum(fp_arr) + np.sum(fn_arr))
    obs_iou = float(np.sum(tp_arr) / denom_obs) if denom_obs > 0 else 1.0

    n_blk = tp_arr.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blk, size=(n_boot, n_blk))
    tp_b = np.sum(tp_arr[idx], axis=1)
    fp_b = np.sum(fp_arr[idx], axis=1)
    fn_b = np.sum(fn_arr[idx], axis=1)
    denom_b = tp_b + fp_b + fn_b
    ious = np.where(denom_b > 0, tp_b / np.maximum(denom_b, 1e-12), 1.0)
    lo = float(np.quantile(ious, alpha / 2.0))
    hi = float(np.quantile(ious, 1.0 - alpha / 2.0))
    return round(obs_iou, 6), (round(lo, 6), round(hi, 6))


def mixed_effects_method_comparison(
    df: pd.DataFrame,
    *,
    metric_col: str = "iou",
    method_col: str = "method",
    event_col: str = "event",
    baseline_method: str = "static_db",
) -> list[dict[str, Any]]:
    """Random-intercept linear mixed model: metric ~ C(method) + (1 | event) via ML."""
    clean = df[[metric_col, method_col, event_col]].dropna().copy()
    methods = sorted(clean[method_col].unique())
    if baseline_method not in methods or len(methods) < 2:
        return []

    other_methods = [m for m in methods if m != baseline_method]
    events = sorted(clean[event_col].unique())
    ev_map = {e: i for i, e in enumerate(events)}
    ev_idx = clean[event_col].map(ev_map).to_numpy(dtype=np.int64)
    y = clean[metric_col].to_numpy(dtype=np.float64)

    # Design matrix X: intercept + indicator for each non-baseline method
    x_cols = [np.ones(len(clean), dtype=np.float64)]
    for m in other_methods:
        x_cols.append((clean[method_col] == m).to_numpy(dtype=np.float64))
    X = np.column_stack(x_cols)
    n, p = X.shape
    n_ev = len(events)

    def _neg_loglik(params: NDArray[np.float64]) -> float:
        log_su2, log_se2 = float(params[0]), float(params[1])
        su2 = np.exp(log_su2)
        se2 = np.exp(log_se2)
        # GLS with block-diagonal compound symmetry per event
        xt_vinv_x = np.zeros((p, p), dtype=np.float64)
        xt_vinv_y = np.zeros(p, dtype=np.float64)
        logdet = 0.0
        y_vinv_y = 0.0
        for g in range(n_ev):
            mask = ev_idx == g
            Xg = X[mask]
            yg = y[mask]
            ng = len(yg)
            # Sherman-Morrison for (se2*I + su2*11^T)^{-1}
            c = su2 / (se2 * (se2 + ng * su2))
            logdet += (ng - 1) * np.log(se2) + np.log(se2 + ng * su2)
            vinv_xg = Xg / se2 - c * np.ones((ng, 1)) @ np.sum(Xg, axis=0, keepdims=True)
            vinv_yg = yg / se2 - c * np.sum(yg)
            xt_vinv_x += Xg.T @ vinv_xg
            xt_vinv_y += Xg.T @ vinv_yg
            y_vinv_y += float(yg @ vinv_yg)
        beta = np.linalg.solve(xt_vinv_x + 1e-10 * np.eye(p), xt_vinv_y)
        quad = max(0.0, y_vinv_y - float(beta @ xt_vinv_y))
        return float(0.5 * (logdet + quad + n * np.log(2.0 * np.pi)))

    res = optimize.minimize(_neg_loglik, x0=np.array([-2.0, -2.0]), method="BFGS")
    su2 = float(np.exp(res.x[0]))
    se2 = float(np.exp(res.x[1]))

    xt_vinv_x = np.zeros((p, p), dtype=np.float64)
    xt_vinv_y = np.zeros(p, dtype=np.float64)
    for g in range(n_ev):
        mask = ev_idx == g
        Xg = X[mask]
        yg = y[mask]
        ng = len(yg)
        c = su2 / (se2 * (se2 + ng * su2))
        vinv_xg = Xg / se2 - c * np.ones((ng, 1)) @ np.sum(Xg, axis=0, keepdims=True)
        vinv_yg = yg / se2 - c * np.sum(yg)
        xt_vinv_x += Xg.T @ vinv_xg
        xt_vinv_y += Xg.T @ vinv_yg

    cov_beta = np.linalg.inv(xt_vinv_x + 1e-10 * np.eye(p))
    beta = cov_beta @ xt_vinv_y
    se_beta = np.sqrt(np.diag(cov_beta))
    icc = su2 / (su2 + se2) if (su2 + se2) > 0 else 0.0

    raw_p: list[float] = []
    out: list[dict[str, Any]] = []
    for idx_m, m in enumerate(other_methods, start=1):
        est = float(beta[idx_m])
        se = float(se_beta[idx_m])
        z = est / se if se > 0 else 0.0
        pval = float(2.0 * stats.norm.sf(abs(z)))
        raw_p.append(pval)
        out.append(
            {
                "method": m,
                "baseline": baseline_method,
                "delta_estimate": round(est, 6),
                "se": round(se, 6),
                "z_stat": round(z, 4),
                "p_value": round(pval, 6),
                "icc_event": round(icc, 4),
            }
        )
    adj_p = holm_bonferroni(raw_p)
    for row, hp in zip(out, adj_p, strict=True):
        row["p_holm"] = round(hp, 6)
    return out


def bayesian_signed_rank(
    a: NDArray[np.floating[Any]],
    b: NDArray[np.floating[Any]],
    *,
    rope: float = 0.01,
    n_mc: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Dirichlet-process Bayesian signed-rank test (Benavoli et al. 2017) with ROPE."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    diff = diff[np.isfinite(diff)]
    n = diff.size
    if n == 0:
        return {"p_a_gt_b": float("nan"), "p_rope": float("nan"), "p_b_gt_a": float("nan")}

    # Append pseudo-observation z_0 = 0 with weight s=1 (prior)
    z = np.concatenate([[0.0], diff])
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.ones(n + 1, dtype=np.float64), size=n_mc)

    # Posterior samples of P(Z > rope), P(|Z| <= rope), P(Z < -rope) via pairwise sums
    # Exact O(n^2) per MC draw is small since n_events <= 50
    p_right = np.zeros(n_mc, dtype=np.float64)
    p_rope = np.zeros(n_mc, dtype=np.float64)
    p_left = np.zeros(n_mc, dtype=np.float64)
    pair_avg = 0.5 * (z[:, None] + z[None, :])
    gt_mask = pair_avg > rope
    lt_mask = pair_avg < -rope
    eq_mask = (~gt_mask) & (~lt_mask)

    for k in range(n_mc):
        w = weights[k]
        ww = np.outer(w, w)
        p_right[k] = np.sum(ww[gt_mask])
        p_rope[k] = np.sum(ww[eq_mask])
        p_left[k] = np.sum(ww[lt_mask])

    return {
        "p_a_gt_b": round(float(np.mean(p_right)), 4),
        "p_rope": round(float(np.mean(p_rope)), 4),
        "p_b_gt_a": round(float(np.mean(p_left)), 4),
        "mean_diff": round(float(np.mean(diff)), 6),
    }


def power_analysis_paired_iou(
    observed_diffs: NDArray[np.floating[Any]],
    *,
    target_delta: float = 0.05,
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> dict[str, Any]:
    """Estimate number of events required to detect `target_delta` IoU difference."""
    d = np.asarray(observed_diffs, dtype=np.float64)
    d = d[np.isfinite(d)]
    sd = float(np.std(d, ddof=1)) if d.size > 1 else 0.15
    sd = max(sd, 1e-6)
    effect_dz = target_delta / sd

    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(target_power))
    n_approx = int(np.ceil(((z_alpha + z_beta) / effect_dz) ** 2)) + 1

    # Refine with exact two-sided non-central t power
    n_req = max(3, n_approx - 2)
    while n_req < 10000:
        df = n_req - 1
        crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
        ncp = effect_dz * np.sqrt(n_req)
        pwr = float(1.0 - stats.nct.cdf(crit, df=df, nc=ncp) + stats.nct.cdf(-crit, df=df, nc=ncp))
        if pwr >= target_power:
            break
        n_req += 1

    return {
        "target_delta_iou": target_delta,
        "observed_sd_diff": round(sd, 6),
        "cohens_dz": round(effect_dz, 4),
        "alpha": alpha,
        "target_power": target_power,
        "required_n_events": n_req,
        "current_n_events": int(d.size),
    }


__all__ = [
    "bayesian_signed_rank",
    "estimate_variogram_range_px",
    "event_bootstrap_ci",
    "holm_bonferroni",
    "mixed_effects_method_comparison",
    "paired_wilcoxon",
    "power_analysis_paired_iou",
    "spatial_block_bootstrap_ci",
]
