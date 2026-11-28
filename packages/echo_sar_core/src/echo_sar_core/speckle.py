"""Linear-domain vectorized SAR speckle filter library and quality metrics."""

from __future__ import annotations

from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import median_filter as scipy_median_filter
from scipy.ndimage import sobel, uniform_filter

FloatArray = NDArray[np.float32]
SpeckleMethod = Literal[
    "none",
    "boxcar",
    "median",
    "lee",
    "refined_lee",
    "gamma_map",
    "frost",
    "nlm",
]


def db_to_linear(db: FloatArray) -> FloatArray:
    """Convert backscatter from decibels (dB) to linear power scale."""
    return cast(FloatArray, np.power(10.0, np.clip(db, -60.0, 30.0) / 10.0).astype(np.float32))


def linear_to_db(linear: FloatArray, eps: float = 1e-6) -> FloatArray:
    """Convert linear backscatter power to decibels (dB)."""
    return (10.0 * np.log10(np.clip(linear, eps, None))).astype(np.float32)


def generate_synthetic_speckle(
    truth: FloatArray,
    *,
    looks: float = 4.4,
    seed: int = 42,
) -> FloatArray:
    """Apply Gamma-distributed multiplicative speckle (mean=1) over known linear truth."""
    rng = np.random.default_rng(seed)
    noise = rng.gamma(shape=looks, scale=1.0 / looks, size=truth.shape).astype(np.float32)
    return (np.clip(truth, 0.0, None) * noise).astype(np.float32)


def estimate_enl(img: FloatArray, mask: NDArray[np.bool_] | None = None) -> float:
    """Estimate Equivalent Number of Looks (mean^2 / var) on a homogeneous linear region."""
    vals = img[mask] if mask is not None else img.ravel()
    finite = vals[np.isfinite(vals) & (vals > 0)]
    if finite.size < 4:
        return 0.0
    var = float(np.var(finite))
    if var <= 1e-12:
        return float("inf")
    mean = float(np.mean(finite))
    return (mean * mean) / var


def edge_preservation_index(filtered: FloatArray, reference: FloatArray) -> float:
    """Compute gradient-magnitude correlation (EPI) between filtered and reference images."""
    gx_f = sobel(filtered.astype(np.float64), axis=1)
    gy_f = sobel(filtered.astype(np.float64), axis=0)
    grad_f = np.hypot(gx_f, gy_f).ravel()

    gx_r = sobel(reference.astype(np.float64), axis=1)
    gy_r = sobel(reference.astype(np.float64), axis=0)
    grad_r = np.hypot(gx_r, gy_r).ravel()

    valid = np.isfinite(grad_f) & np.isfinite(grad_r)
    if np.count_nonzero(valid) < 4:
        return 0.0
    gf = grad_f[valid] - np.mean(grad_f[valid])
    gr = grad_r[valid] - np.mean(grad_r[valid])
    denom = float(np.linalg.norm(gf) * np.linalg.norm(gr))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(gf, gr) / denom)


def _local_stats(img: FloatArray, window_size: int) -> tuple[FloatArray, FloatArray]:
    arr = np.nan_to_num(img, nan=0.0).astype(np.float64)
    mean = uniform_filter(arr, size=window_size, mode="reflect")
    sq_mean = uniform_filter(arr * arr, size=window_size, mode="reflect")
    var = np.maximum(sq_mean - mean * mean, 0.0)
    return mean.astype(np.float32), var.astype(np.float32)


def boxcar_filter(img: FloatArray, window_size: int = 5) -> FloatArray:
    """Isotropic spatial boxcar (mean) filter in linear domain."""
    arr = np.nan_to_num(img, nan=0.0).astype(np.float64)
    return cast(
        FloatArray, uniform_filter(arr, size=window_size, mode="reflect").astype(np.float32)
    )


def median_filter(img: FloatArray, window_size: int = 5) -> FloatArray:
    """Spatial median filter in linear domain."""
    arr = np.nan_to_num(img, nan=0.0).astype(np.float32)
    return cast(
        FloatArray, scipy_median_filter(arr, size=window_size, mode="reflect").astype(np.float32)
    )


def lee_filter(img: FloatArray, window_size: int = 5, enl: float = 4.4) -> FloatArray:
    """Lee (1980) MMSE local-statistics speckle filter in linear domain."""
    mean, var = _local_stats(img, window_size)
    cu2 = 1.0 / enl
    ci2 = var / np.maximum(mean * mean, 1e-12)
    weight = np.clip(1.0 - (cu2 / np.maximum(ci2, 1e-12)), 0.0, 1.0)
    return cast(FloatArray, (mean + weight * (img - mean)).astype(np.float32))


def refined_lee_filter(img: FloatArray, window_size: int = 7, enl: float = 4.4) -> FloatArray:
    """Refined Lee (1981) directional edge-preserving speckle filter in linear domain."""
    arr = np.nan_to_num(img, nan=0.0).astype(np.float64)
    gx = sobel(arr, axis=1)
    gy = sobel(arr, axis=0)
    angle = np.mod(np.arctan2(gy, gx), np.pi)  # [0, pi)

    half = window_size // 2
    padded = np.pad(arr, half, mode="reflect")
    h, w = arr.shape
    cu2 = 1.0 / enl

    # Compute 4 directional half-plane masks inside the window (horizontal, diag1, vertical, diag2)
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    dir_masks = [
        (yy >= 0),  # 0: horizontal edge -> upper/lower split
        (yy + xx >= 0),  # 1: 45 deg
        (xx >= 0),  # 2: vertical edge
        (yy - xx >= 0),  # 3: 135 deg
    ]
    orient_idx = np.clip((angle / (np.pi / 4.0)).astype(np.int32), 0, 3)
    out = np.empty((h, w), dtype=np.float32)

    for idx, mask in enumerate(dir_masks):
        sel = orient_idx == idx
        if not np.any(sel):
            continue
        # Evaluate both halves of the split window and pick the side with lower variance
        best_mean = np.zeros((h, w), dtype=np.float64)
        best_var = np.full((h, w), np.inf, dtype=np.float64)
        for side_mask in (mask, ~mask):
            pts_y, pts_x = np.where(side_mask)
            acc = np.zeros((h, w), dtype=np.float64)
            acc2 = np.zeros((h, w), dtype=np.float64)
            for dy, dx in zip(pts_y, pts_x, strict=True):
                patch = padded[dy : dy + h, dx : dx + w]
                acc += patch
                acc2 += patch * patch
            n = float(len(pts_y))
            m = acc / n
            v = np.maximum(acc2 / n - m * m, 0.0)
            better = v < best_var
            best_mean = np.where(better, m, best_mean)
            best_var = np.where(better, v, best_var)

        ci2 = best_var / np.maximum(best_mean * best_mean, 1e-12)
        weight = np.clip(1.0 - (cu2 / np.maximum(ci2, 1e-12)), 0.0, 1.0)
        est = (best_mean + weight * (arr - best_mean)).astype(np.float32)
        out[sel] = est[sel]

    return out


def gamma_map_filter(img: FloatArray, window_size: int = 5, enl: float = 4.4) -> FloatArray:
    """Lopes et al. (1990) Gamma-MAP three-regime speckle filter in linear domain."""
    mean, var = _local_stats(img, window_size)
    cu = np.sqrt(1.0 / enl)
    cmax = np.sqrt(2.0) * cu
    ci = np.sqrt(var) / np.maximum(mean, 1e-12)

    alpha = (1.0 + cu * cu) / np.maximum(ci * ci - cu * cu, 1e-12)
    b = alpha - enl - 1.0
    disc = np.maximum(b * b * mean * mean + 4.0 * alpha * enl * mean * img, 0.0)
    map_est = (b * mean + np.sqrt(disc)) / np.maximum(2.0 * alpha, 1e-12)

    out = np.where(ci <= cu, mean, np.where(ci >= cmax, img, map_est))
    return np.clip(out, 0.0, None).astype(np.float32)


def frost_filter(
    img: FloatArray,
    window_size: int = 5,
    damping: float = 1.0,
    enl: float = 4.4,
) -> FloatArray:
    """Frost et al. (1982) exponentially damped adaptive speckle filter."""
    mean, var = _local_stats(img, window_size)
    ci2 = var / np.maximum(mean * mean, 1e-12)
    k = damping * ci2 * enl

    half = window_size // 2
    padded = np.pad(np.nan_to_num(img, nan=0.0).astype(np.float64), half, mode="reflect")
    h, w = img.shape
    num = np.zeros((h, w), dtype=np.float64)
    den = np.zeros((h, w), dtype=np.float64)

    for dy in range(window_size):
        for dx in range(window_size):
            dist = float(np.hypot(dy - half, dx - half))
            wt = np.exp(-k * dist)
            patch = padded[dy : dy + h, dx : dx + w]
            num += wt * patch
            den += wt

    return cast(FloatArray, (num / np.maximum(den, 1e-12)).astype(np.float32))


def nlm_filter(
    img: FloatArray,
    patch_size: int = 3,
    search_window: int = 7,
    h_param: float = 1.0,
    enl: float = 4.4,
) -> FloatArray:
    """Vectorized Non-Local Means speckle filter in linear domain."""
    arr = np.nan_to_num(img, nan=0.0).astype(np.float64)
    half_s = search_window // 2
    h, w = arr.shape
    padded = np.pad(arr, half_s, mode="reflect")
    mean_local = np.maximum(uniform_filter(arr, size=patch_size, mode="reflect"), 1e-6)
    norm_h2 = max((h_param * h_param) / enl, 1e-6)

    acc = np.zeros((h, w), dtype=np.float64)
    w_sum = np.zeros((h, w), dtype=np.float64)

    for dy in range(-half_s, half_s + 1):
        for dx in range(-half_s, half_s + 1):
            shifted = padded[half_s + dy : half_s + dy + h, half_s + dx : half_s + dx + w]
            rel_diff2 = ((arr - shifted) / mean_local) ** 2
            patch_dist = uniform_filter(rel_diff2, size=patch_size, mode="reflect")
            wt = np.exp(-patch_dist / norm_h2)
            acc += wt * shifted
            w_sum += wt

    return cast(FloatArray, (acc / np.maximum(w_sum, 1e-12)).astype(np.float32))


def multitemporal_filter(stack: NDArray[np.float32], window_size: int = 5) -> NDArray[np.float32]:
    """Quegan & Yu (2001) multi-temporal linear speckle filter on a (T, H, W) stack."""
    if stack.ndim != 3 or stack.shape[0] < 1:
        raise ValueError("stack must have shape (T, H, W) with T >= 1")
    t_count = stack.shape[0]
    means = np.stack([boxcar_filter(stack[i], window_size=window_size) for i in range(t_count)])
    ratios = np.mean(stack / np.maximum(means, 1e-6), axis=0)
    return cast(NDArray[np.float32], (means * ratios[None, :, :]).astype(np.float32))


def apply_speckle_filter(
    img: FloatArray,
    method: SpeckleMethod = "refined_lee",
    *,
    window_size: int = 5,
    enl: float = 4.4,
) -> FloatArray:
    """Dispatch to a linear-domain speckle filter by name."""
    if method == "none":
        return img.astype(np.float32)
    if method == "boxcar":
        return boxcar_filter(img, window_size=window_size)
    if method == "median":
        return median_filter(img, window_size=window_size)
    if method == "lee":
        return lee_filter(img, window_size=window_size, enl=enl)
    if method == "refined_lee":
        return refined_lee_filter(img, window_size=max(window_size, 5), enl=enl)
    if method == "gamma_map":
        return gamma_map_filter(img, window_size=window_size, enl=enl)
    if method == "frost":
        return frost_filter(img, window_size=window_size, enl=enl)
    if method == "nlm":
        return nlm_filter(img, search_window=max(window_size, 5), enl=enl)
    raise ValueError(f"Unknown speckle filter method: {method}")
