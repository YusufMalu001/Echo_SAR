"""Spatial statistics: empirical variograms, local variance, GLCM, and Moran's I."""

from __future__ import annotations

from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import uniform_filter

FloatArray = NDArray[np.float32]


def empirical_variogram(
    img: FloatArray,
    *,
    max_lag: int = 20,
    n_lags: int = 10,
) -> tuple[list[int], list[float]]:
    """Compute isotropic horizontal+vertical empirical semivariogram."""
    arr = np.nan_to_num(img, nan=float(np.nanmean(img))).astype(np.float64)
    lags = np.unique(np.linspace(1, max_lag, n_lags, dtype=int)).tolist()
    semivars: list[float] = []
    for lag in lags:
        if lag >= arr.shape[0] or lag >= arr.shape[1]:
            semivars.append(0.0)
            continue
        dx = arr[:, lag:] - arr[:, :-lag]
        dy = arr[lag:, :] - arr[:-lag, :]
        sv = 0.5 * float(np.mean(np.concatenate([(dx * dx).ravel(), (dy * dy).ravel()])))
        semivars.append(round(sv, 5))
    return lags, semivars


def local_variance_map(img: FloatArray, window_size: int = 5) -> FloatArray:
    """Compute sliding-window local variance map."""
    arr = np.nan_to_num(img, nan=0.0).astype(np.float64)
    m = uniform_filter(arr, size=window_size, mode="reflect")
    m2 = uniform_filter(arr * arr, size=window_size, mode="reflect")
    return cast(FloatArray, np.maximum(m2 - m * m, 0.0).astype(np.float32))


def glcm_features(img: FloatArray, *, levels: int = 16) -> dict[str, float]:
    """Compute horizontal 1-pixel Gray-Level Co-occurrence Matrix texture features."""
    arr = np.nan_to_num(img, nan=float(np.nanmean(img))).astype(np.float64)
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi <= lo:
        return {"contrast": 0.0, "homogeneity": 1.0, "energy": 1.0, "entropy": 0.0}
    q = np.clip(((arr - lo) / (hi - lo) * (levels - 1)).astype(np.int32), 0, levels - 1)
    left = q[:, :-1].ravel()
    right = q[:, 1:].ravel()
    glcm = np.zeros((levels, levels), dtype=np.float64)
    np.add.at(glcm, (left, right), 1.0)
    glcm = glcm + glcm.T
    glcm /= max(float(np.sum(glcm)), 1.0)

    ii, jj = np.mgrid[0:levels, 0:levels]
    contrast = float(np.sum(glcm * ((ii - jj) ** 2)))
    homogeneity = float(np.sum(glcm / (1.0 + np.abs(ii - jj))))
    energy = float(np.sum(glcm * glcm))
    nz = glcm[glcm > 0]
    entropy = float(-np.sum(nz * np.log2(nz)))
    return {
        "contrast": round(contrast, 4),
        "homogeneity": round(homogeneity, 4),
        "energy": round(energy, 4),
        "entropy": round(entropy, 4),
    }


def morans_i(img: FloatArray) -> float:
    """Compute global Moran's I spatial autocorrelation using 4-neighbor rook contiguity."""
    arr = np.nan_to_num(img, nan=float(np.nanmean(img))).astype(np.float64)
    z = arr - np.mean(arr)
    denom = float(np.sum(z * z))
    if denom <= 1e-12:
        return 0.0
    # 4-neighbor sum of products
    num = float(np.sum(z[:, :-1] * z[:, 1:]) * 2.0 + np.sum(z[:-1, :] * z[1:, :]) * 2.0)
    h, w = arr.shape
    n = float(h * w)
    s0 = float(2 * h * (w - 1) + 2 * (h - 1) * w)
    return round(float((n / s0) * (num / denom)), 5)
