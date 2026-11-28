"""Auxiliary terrain, radar-geometry, HAND, and permanent-water mask layers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

BoolArray = NDArray[np.bool_]
FloatArray = NDArray[np.float32]


@dataclass(frozen=True)
class MaskLayer:
    """Boolean mask raster paired with provenance metadata."""

    name: str
    mask: BoolArray
    provenance: dict[str, Any]


def compute_slope_mask(
    dem: FloatArray,
    pixel_size_m: float = 30.0,
    max_slope_deg: float = 15.0,
) -> MaskLayer:
    """Compute steep-slope exclusion mask (True where slope > max_slope_deg)."""
    gy, gx = np.gradient(dem.astype(np.float64), pixel_size_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    mask = (slope_deg > max_slope_deg).astype(np.bool_)
    return MaskLayer(
        name="steep_slope_exclusion",
        mask=mask,
        provenance={
            "method": "central_difference_gradient",
            "pixel_size_m": pixel_size_m,
            "max_slope_deg": max_slope_deg,
            "masked_fraction": round(float(np.mean(mask)), 6),
        },
    )


def compute_shadow_layover_mask(
    dem: FloatArray,
    incidence_angle_deg: float = 39.0,
    pixel_size_m: float = 30.0,
    look_direction: str = "right_descending",
) -> MaskLayer:
    """Approximate radar shadow and layover mask from DEM terrain slope vs. incidence angle.

    - Layover occurs where terrain foreslope >= incidence angle (theta_i).
    - Shadow occurs where terrain backslope >= (90 - theta_i).
    """
    _, gx = np.gradient(dem.astype(np.float64), pixel_size_m)
    # Approximate range slope along x-axis (signed by look direction)
    sign = 1.0 if "descending" in look_direction.lower() else -1.0
    range_slope_deg = np.degrees(np.arctan(sign * gx))
    layover = range_slope_deg >= incidence_angle_deg
    shadow = (-range_slope_deg) >= (90.0 - incidence_angle_deg)
    mask = (layover | shadow).astype(np.bool_)
    return MaskLayer(
        name="radar_shadow_layover",
        mask=mask,
        provenance={
            "method": "dem_incidence_geometry_approx",
            "incidence_angle_deg": incidence_angle_deg,
            "pixel_size_m": pixel_size_m,
            "look_direction": look_direction,
            "layover_pixels": int(np.count_nonzero(layover)),
            "shadow_pixels": int(np.count_nonzero(shadow)),
        },
    )


def compute_hand_array(
    dem: FloatArray,
    stream_accum_threshold: int = 50,
) -> FloatArray:
    """Compute Height Above Nearest Drainage (HAND) using D8 steepest-descent routing.

    1. Route each pixel to its steepest D8 downslope neighbor (pits drain to self).
    2. Accumulate upslope contributing area in topological (highest-to-lowest) order.
    3. Define drainage network where flow accumulation >= stream_accum_threshold.
    4. Trace each pixel downstream to its nearest drainage cell and compute elevation diff.
    """
    h, w = dem.shape
    elev = dem.astype(np.float64)
    n_cells = h * w

    # D8 neighbor offsets
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    dists = [np.sqrt(2.0), 1.0, np.sqrt(2.0), 1.0, 1.0, np.sqrt(2.0), 1.0, np.sqrt(2.0)]

    receiver = np.arange(n_cells, dtype=np.int32)
    max_drop = np.zeros((h, w), dtype=np.float64)

    for (dy, dx), dist in zip(offsets, dists, strict=True):
        y0 = max(0, -dy)
        y1 = min(h, h - dy)
        x0 = max(0, -dx)
        x1 = min(w, w - dx)

        src_slice = elev[y0:y1, x0:x1]
        dst_slice = elev[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        drop = (src_slice - dst_slice) / dist

        yy, xx = np.mgrid[y0:y1, x0:x1]
        dst_idx = (yy + dy) * w + (xx + dx)
        better = drop > max_drop[y0:y1, x0:x1]
        max_drop[y0:y1, x0:x1] = np.where(better, drop, max_drop[y0:y1, x0:x1])

        src_idx = (yy * w + xx)[better]
        receiver[src_idx] = dst_idx[better]

    # Process cells in descending elevation order for D8 flow accumulation
    order = np.argsort(-elev.ravel(), kind="mergesort")
    accum = np.ones(n_cells, dtype=np.int32)
    for idx in order:
        rec = int(receiver[idx])
        if rec != idx:
            accum[rec] += accum[idx]

    is_stream = accum >= stream_accum_threshold
    # Trace downstream elevation in ascending order (streams -> hillslopes)
    drain_elev = np.where(is_stream, elev.ravel(), np.nan)
    for idx in order[::-1]:
        if np.isnan(drain_elev[idx]):
            rec = int(receiver[idx])
            drain_elev[idx] = (
                drain_elev[rec] if not np.isnan(drain_elev[rec]) else elev.ravel()[idx]
            )

    hand = np.maximum(elev.ravel() - drain_elev, 0.0).reshape(h, w)
    return cast(FloatArray, hand.astype(np.float32))


def compute_hand_mask(
    dem: FloatArray,
    max_hand_m: float = 15.0,
    stream_accum_threshold: int = 50,
) -> MaskLayer:
    """Compute HAND flood-susceptibility mask (True where HAND <= max_hand_m)."""
    hand = compute_hand_array(dem, stream_accum_threshold=stream_accum_threshold)
    mask = (hand <= max_hand_m).astype(np.bool_)
    return MaskLayer(
        name="hand_susceptibility",
        mask=mask,
        provenance={
            "method": "d8_steepest_descent_hand",
            "max_hand_m": max_hand_m,
            "stream_accum_threshold": stream_accum_threshold,
            "susceptible_fraction": round(float(np.mean(mask)), 6),
        },
    )


def compute_jrc_permanent_water_mask(
    occurrence_pct: FloatArray,
    min_occurrence_pct: float = 80.0,
) -> MaskLayer:
    """Compute permanent-water mask from JRC Global Surface Water occurrence (%)."""
    mask = (np.nan_to_num(occurrence_pct, nan=0.0) >= min_occurrence_pct).astype(np.bool_)
    return MaskLayer(
        name="jrc_permanent_water",
        mask=mask,
        provenance={
            "method": "jrc_gsw_occurrence_threshold",
            "min_occurrence_pct": min_occurrence_pct,
            "permanent_water_fraction": round(float(np.mean(mask)), 6),
        },
    )
