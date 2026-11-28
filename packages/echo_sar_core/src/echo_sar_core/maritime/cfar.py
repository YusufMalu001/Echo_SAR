"""Maritime SAR ship detection: land masking, CA-CFAR, and two-parameter CFAR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import label, uniform_filter

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class ShipDetection:
    """Single detected vessel cluster."""

    centroid_y: float
    centroid_x: float
    area_px: int
    peak_score: float
    bbox_yx: tuple[int, int, int, int]


def _ring_stats(
    intensity: FloatArray,
    guard_radius: int,
    bg_radius: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute local background mean and std in the annular window [guard, bg]."""
    arr = np.nan_to_num(intensity, nan=0.0).astype(np.float64)
    w_bg = 2 * bg_radius + 1
    w_gd = 2 * guard_radius + 1
    n_bg = float(w_bg * w_bg)
    n_gd = float(w_gd * w_gd)
    n_ring = max(n_bg - n_gd, 1.0)

    sum_bg = uniform_filter(arr, size=w_bg, mode="reflect") * n_bg
    sum_gd = uniform_filter(arr, size=w_gd, mode="reflect") * n_gd
    mean_ring = (sum_bg - sum_gd) / n_ring

    sq_bg = uniform_filter(arr * arr, size=w_bg, mode="reflect") * n_bg
    sq_gd = uniform_filter(arr * arr, size=w_gd, mode="reflect") * n_gd
    var_ring = np.maximum((sq_bg - sq_gd) / n_ring - mean_ring * mean_ring, 1e-8)
    return mean_ring, np.sqrt(var_ring)


def ca_cfar(
    intensity: FloatArray,
    land_mask: BoolArray | None = None,
    *,
    guard_radius: int = 4,
    bg_radius: int = 12,
    pfa: float = 1e-4,
    looks: float = 4.4,
) -> tuple[BoolArray, FloatArray]:
    """Cell-Averaging CFAR on linear SAR intensity with optional land masking."""
    mean_bg, _ = _ring_stats(intensity, guard_radius, bg_radius)
    # Gamma clutter multiplier scaled for multi-look SAR
    alpha = max(1.0 + np.sqrt(1.0 / looks) * (-np.log10(pfa)), 2.5)
    thresh = alpha * mean_bg
    det = intensity > thresh
    if land_mask is not None:
        det &= ~land_mask
    score = (intensity / np.maximum(mean_bg, 1e-6)).astype(np.float32)
    return det.astype(np.bool_), score


def two_param_cfar(
    intensity: FloatArray,
    land_mask: BoolArray | None = None,
    *,
    guard_radius: int = 4,
    bg_radius: int = 12,
    k_sigma: float = 4.5,
    clutter_model: Literal["gamma", "k_dist"] = "k_dist",
) -> tuple[BoolArray, FloatArray]:
    """Two-parameter CFAR: I > mu_bg + k_eff * sigma_bg (Gamma or K-dist clutter tail)."""
    mean_bg, std_bg = _ring_stats(intensity, guard_radius, bg_radius)
    # K-distribution has heavier clutter tails -> slightly higher multiplier for equal PFA
    k_eff = k_sigma * (1.15 if clutter_model == "k_dist" else 1.0)
    thresh = mean_bg + k_eff * std_bg
    det = intensity > thresh
    if land_mask is not None:
        det &= ~land_mask
    z = ((intensity - mean_bg) / np.maximum(std_bg, 1e-6)).astype(np.float32)
    return det.astype(np.bool_), z


def cluster_ship_detections(det_mask: BoolArray, score: FloatArray) -> list[ShipDetection]:
    """Group CFAR-detected pixels into vessel objects."""
    labeled, n = label(det_mask)
    ships: list[ShipDetection] = []
    for idx in range(1, n + 1):
        ys, xs = np.where(labeled == idx)
        if ys.size == 0:
            continue
        ships.append(
            ShipDetection(
                centroid_y=round(float(np.mean(ys)), 2),
                centroid_x=round(float(np.mean(xs)), 2),
                area_px=int(ys.size),
                peak_score=round(float(np.max(score[ys, xs])), 3),
                bbox_yx=(int(np.min(ys)), int(np.min(xs)), int(np.max(ys)), int(np.max(xs))),
            )
        )
    return ships


def generate_synthetic_maritime_scene(
    *,
    size: int = 192,
    sea_state_roughness: float = 1.0,
    ship_sizes: tuple[int, ...] = (3, 5, 9),
    include_coast: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a synthetic Sentinel-1 maritime intensity scene (K-dist sea + ships + coast)."""
    rng = np.random.default_rng(seed)
    # K-distributed ocean clutter: texture * speckle
    alpha_sea = max(6.0 / max(sea_state_roughness, 0.2), 1.5)
    texture = rng.gamma(shape=alpha_sea, scale=1.0 / alpha_sea, size=(size, size))
    speckle = rng.gamma(shape=4.4, scale=1.0 / 4.4, size=(size, size))
    sea_mean = 0.02 * sea_state_roughness
    intensity = (sea_mean * texture * speckle).astype(np.float32)

    land_mask = np.zeros((size, size), dtype=bool)
    if include_coast:
        land_mask[:, :24] = True
        intensity[land_mask] = (
            0.15 * rng.gamma(shape=4.4, scale=1.0 / 4.4, size=np.count_nonzero(land_mask))
        ).astype(np.float32)

    gt_mask = np.zeros((size, size), dtype=bool)
    gt_ships: list[dict[str, Any]] = []
    for i, s_sz in enumerate(ship_sizes):
        r = max(s_sz // 2, 1)
        cy = min(25 + i * max((size - 50) // max(len(ship_sizes), 1), 15), size - r - 2)
        cx = min(35 + (i % 2) * (size // 3), size - r - 2)
        y0, y1 = cy - r, cy + r + 1
        x0, x1 = cx - r, cx + r + 1
        gt_mask[y0:y1, x0:x1] = True
        intensity[y0:y1, x0:x1] = (
            0.85 * rng.gamma(shape=6.0, scale=1.0 / 6.0, size=(y1 - y0, x1 - x0))
        ).astype(np.float32)
        gt_ships.append({"size_px": s_sz, "cy": cy, "cx": cx})

    return {
        "intensity": intensity,
        "land_mask": land_mask,
        "gt_mask": gt_mask,
        "gt_ships": gt_ships,
    }
