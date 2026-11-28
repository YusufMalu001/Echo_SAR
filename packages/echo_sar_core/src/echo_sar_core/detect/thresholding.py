"""Change operators and single/hierarchical thresholding algorithms."""

from __future__ import annotations

from typing import cast

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]


def pixel_diff_db(pre_db: FloatArray, post_db: FloatArray) -> FloatArray:
    """Compute signed dB difference (post - pre); negative values indicate backscatter drop."""
    return cast(FloatArray, (post_db - pre_db).astype(np.float32))


def intensity_ratio(pre_lin: FloatArray, post_lin: FloatArray, eps: float = 1e-6) -> FloatArray:
    """Compute linear intensity ratio (post / pre)."""
    return cast(
        FloatArray, (np.clip(post_lin, eps, None) / np.clip(pre_lin, eps, None)).astype(np.float32)
    )


def log_ratio(pre_lin: FloatArray, post_lin: FloatArray, eps: float = 1e-6) -> FloatArray:
    """Compute log-ratio 10 * log10(post / pre) in dB."""
    ratio = intensity_ratio(pre_lin, post_lin, eps=eps)
    return cast(FloatArray, (10.0 * np.log10(np.clip(ratio, eps, None))).astype(np.float32))


def otsu_threshold(values: FloatArray, valid: BoolArray | None = None, n_bins: int = 128) -> float:
    """Compute Otsu's between-class variance maximizing threshold."""
    arr = values[valid] if valid is not None else values.ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size < 4:
        return -18.0
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi <= lo:
        return lo

    hist, edges = np.histogram(arr, bins=n_bins, range=(lo, hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    weight1 = np.cumsum(hist).astype(np.float64)
    weight2 = np.cumsum(hist[::-1])[::-1].astype(np.float64)
    mean1 = np.cumsum(hist * centers) / np.maximum(weight1, 1e-12)
    mean2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(weight2[::-1], 1e-12))[::-1]
    var_between = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    idx = int(np.argmax(var_between))
    return float(centers[idx])


def kittler_illingworth_threshold(
    values: FloatArray,
    valid: BoolArray | None = None,
    n_bins: int = 128,
) -> float:
    """Compute Kittler & Illingworth (1986) minimum-error threshold."""
    arr = values[valid] if valid is not None else values.ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size < 8:
        return -18.0
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi <= lo:
        return lo

    hist, edges = np.histogram(arr, bins=n_bins, range=(lo, hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    prob = hist.astype(np.float64) / max(float(np.sum(hist)), 1.0)

    best_j = float("inf")
    best_t = float(np.median(arr))
    for k in range(1, n_bins - 1):
        p1 = float(np.sum(prob[:k]))
        p2 = float(np.sum(prob[k:]))
        if p1 < 1e-4 or p2 < 1e-4:
            continue
        m1 = float(np.sum(prob[:k] * centers[:k])) / p1
        m2 = float(np.sum(prob[k:] * centers[k:])) / p2
        s1 = np.sqrt(max(float(np.sum(prob[:k] * (centers[:k] - m1) ** 2)) / p1, 1e-6))
        s2 = np.sqrt(max(float(np.sum(prob[k:] * (centers[k:] - m2) ** 2)) / p2, 1e-6))
        j_val = (
            1.0
            + 2.0 * (p1 * np.log(s1) + p2 * np.log(s2))
            - 2.0 * (p1 * np.log(p1) + p2 * np.log(p2))
        )
        if j_val < best_j:
            best_j = j_val
            best_t = float(centers[k])
    return best_t


def _ashman_d(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    if a.size < 4 or b.size < 4:
        return 0.0
    ma, va = float(np.mean(a)), max(float(np.var(a)), 1e-6)
    mb, vb = float(np.mean(b)), max(float(np.var(b)), 1e-6)
    return float(np.sqrt(2.0) * abs(ma - mb) / np.sqrt(va + vb))


def hsba_threshold(
    img: FloatArray,
    valid: BoolArray | None = None,
    *,
    min_tile_px: int = 32,
    min_ashman_d: float = 2.0,
) -> float:
    """Chini-style Hierarchical Split-Based Approach (HSBA) parametric thresholding.

    Recursively splits the image into quadtree tiles, selects bimodal tiles via
    Ashman's D >= min_ashman_d around a local Otsu split, and computes the
    Kittler-Illingworth threshold on the pooled bimodal tiles.
    """
    h, w = img.shape
    v_mask = valid if valid is not None else np.isfinite(img)
    bimodal_samples: list[FloatArray] = []

    def _visit(y0: int, y1: int, x0: int, x1: int) -> None:
        tile = img[y0:y1, x0:x1]
        t_val = v_mask[y0:y1, x0:x1] & np.isfinite(tile)
        if np.count_nonzero(t_val) < 16:
            return
        vals = tile[t_val]
        t_otsu = otsu_threshold(vals)
        low = vals[vals <= t_otsu].astype(np.float64)
        high = vals[vals > t_otsu].astype(np.float64)
        if _ashman_d(low, high) >= min_ashman_d and min(low.size, high.size) >= 4:
            bimodal_samples.append(vals)
            return
        if (y1 - y0) >= 2 * min_tile_px and (x1 - x0) >= 2 * min_tile_px:
            ym = (y0 + y1) // 2
            xm = (x0 + x1) // 2
            _visit(y0, ym, x0, xm)
            _visit(y0, ym, xm, x1)
            _visit(ym, y1, x0, xm)
            _visit(ym, y1, xm, x1)

    _visit(0, h, 0, w)
    if bimodal_samples:
        pooled = np.concatenate(bimodal_samples).astype(np.float32)
        return kittler_illingworth_threshold(pooled)
    return kittler_illingworth_threshold(img, valid=v_mask)


def distribution_fit_threshold(values: FloatArray, valid: BoolArray | None = None) -> float:
    """Compute threshold from 2-component EM Gaussian fit intersection (inspired by M3 fits)."""
    arr = values[valid] if valid is not None else values.ravel()
    arr = arr[np.isfinite(arr)].astype(np.float64)
    if arr.size < 16:
        return -18.0
    if arr.size > 4096:
        arr = arr[np.linspace(0, arr.size - 1, 4096, dtype=int)]

    # 1D 2-component EM initialization at 20th and 70th percentiles
    m1, m2 = float(np.percentile(arr, 20)), float(np.percentile(arr, 70))
    s1 = s2 = max(float(np.std(arr)) * 0.5, 0.5)
    pi1 = 0.25

    for _ in range(25):
        p1 = pi1 * np.exp(-0.5 * ((arr - m1) / s1) ** 2) / (s1 + 1e-9)
        p2 = (1.0 - pi1) * np.exp(-0.5 * ((arr - m2) / s2) ** 2) / (s2 + 1e-9)
        gamma = p1 / np.maximum(p1 + p2, 1e-12)
        n1 = max(float(np.sum(gamma)), 1.0)
        n2 = max(float(arr.size) - n1, 1.0)
        pi1 = float(np.clip(n1 / arr.size, 0.05, 0.95))
        m1 = float(np.sum(gamma * arr) / n1)
        m2 = float(np.sum((1.0 - gamma) * arr) / n2)
        s1 = max(float(np.sqrt(np.sum(gamma * (arr - m1) ** 2) / n1)), 0.25)
        s2 = max(float(np.sqrt(np.sum((1.0 - gamma) * (arr - m2) ** 2) / n2)), 0.25)

    if m1 > m2:
        m1, m2 = m2, m1
    return 0.5 * (m1 + m2)
