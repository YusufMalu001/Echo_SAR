"""M15 hydrologic plausibility, connectivity filtering, and FwDET-style floodwater depth estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import binary_erosion, distance_transform_edt, label

from echo_sar_core.masks import compute_hand_array

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class DepthResult:
    """FwDET-style floodwater depth output (UNVALIDATED unless calibrated against gauge data)."""

    depth_m: FloatArray
    mean_depth_m: float
    p95_depth_m: float
    max_depth_m: float
    validation_status: str = "UNVALIDATED"


def hand_flood_prior(
    dem: FloatArray,
    *,
    scale_m: float = 5.0,
    hand_arr: FloatArray | None = None,
) -> FloatArray:
    """Compute smooth HAND-conditioned flood-probability prior exp(-HAND / scale_m)."""
    hand = compute_hand_array(dem) if hand_arr is None else hand_arr
    prior = np.exp(-np.maximum(hand, 0.0) / max(scale_m, 1e-3))
    return np.clip(prior, 0.0, 1.0).astype(np.float32)


def hydrologic_connectivity_filter(
    flood_mask: BoolArray,
    dem: FloatArray,
    *,
    jrc_perm: BoolArray | None = None,
    min_isolated_px: int = 25,
    hand_max_m: float = 15.0,
    hand_arr: FloatArray | None = None,
) -> tuple[BoolArray, dict[str, Any]]:
    """Remove small flood components disconnected from permanent channels or low-HAND plains.

    A connected component is retained if:
      1. It touches/overlaps permanent water (`jrc_perm`) or local drainage (`HAND <= 1.0 m`), OR
      2. Its area >= `min_isolated_px` AND its median HAND <= `hand_max_m`.
    """
    mask = np.asarray(flood_mask, dtype=bool)
    if not np.any(mask):
        return mask.copy(), {"n_components_in": 0, "n_components_kept": 0, "px_removed": 0}

    hand = compute_hand_array(dem) if hand_arr is None else hand_arr
    drainage = np.asarray(jrc_perm, dtype=bool) if jrc_perm is not None else np.zeros_like(mask, dtype=bool)

    labeled, n_comp = label(mask, structure=np.ones((3, 3), dtype=int))
    kept_mask = np.zeros_like(mask, dtype=bool)
    n_kept = 0
    for cid in range(1, n_comp + 1):
        comp = labeled == cid
        size = int(np.count_nonzero(comp))
        touches_channel = bool(np.any(comp & drainage))
        low_hand = float(np.median(hand[comp])) <= hand_max_m
        if touches_channel or (size >= min_isolated_px and low_hand):
            kept_mask |= comp
            n_kept += 1

    px_removed = int(np.count_nonzero(mask)) - int(np.count_nonzero(kept_mask))
    return kept_mask, {
        "n_components_in": int(n_comp),
        "n_components_kept": int(n_kept),
        "px_removed": int(px_removed),
        "min_isolated_px": min_isolated_px,
        "hand_max_m": hand_max_m,
    }


def estimate_flood_depth_fwdet(
    flood_mask: BoolArray,
    dem: FloatArray,
    *,
    max_depth_clip_m: float = 15.0,
) -> DepthResult:
    """Estimate floodwater depth (m) via FwDET-style nearest-boundary DEM propagation (Cohen et al., 2019).

    Boundary pixels of `flood_mask` provide local water-surface elevation; interior flooded
    pixels inherit the DEM elevation of their nearest boundary pixel via Euclidean distance transform.
    """
    mask = np.asarray(flood_mask, dtype=bool)
    elev = np.nan_to_num(dem, nan=0.0).astype(np.float32)
    if not np.any(mask):
        zeros = np.zeros_like(elev, dtype=np.float32)
        return DepthResult(zeros, 0.0, 0.0, 0.0)

    eroded = binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)
    boundary = mask & (~eroded)
    if not np.any(boundary):
        boundary = mask

    _, nearest_idx = distance_transform_edt(~boundary, return_indices=True)
    water_surface = elev[nearest_idx[0], nearest_idx[1]]
    depth = np.where(mask, np.clip(water_surface - elev, 0.0, max_depth_clip_m), 0.0).astype(np.float32)

    vals = depth[mask]
    return DepthResult(
        depth_m=depth,
        mean_depth_m=round(float(np.mean(vals)), 4),
        p95_depth_m=round(float(np.percentile(vals, 95)), 4),
        max_depth_m=round(float(np.max(vals)), 4),
        validation_status="UNVALIDATED",
    )
