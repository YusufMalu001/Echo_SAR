"""Speckle experiment E2 (analysis half): ENL gain, EPI, separability, and boundary blur."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import binary_dilation, sobel

from echo_sar_analysis.stats.distributions import jeffries_matusita_distance
from echo_sar_core.speckle import (
    SpeckleMethod,
    apply_speckle_filter,
    db_to_linear,
    edge_preservation_index,
    estimate_enl,
    linear_to_db,
)


def _boundary_gradient(img_db: NDArray[np.float32], boundary_mask: NDArray[np.bool_]) -> float:
    gx = sobel(img_db.astype(np.float64), axis=1)
    gy = sobel(img_db.astype(np.float64), axis=0)
    grad = np.hypot(gx, gy)
    vals = grad[boundary_mask & np.isfinite(grad)]
    return float(np.mean(vals)) if vals.size > 0 else 0.0


def evaluate_speckle_e2(
    vh_db: NDArray[np.float32],
    water_mask: NDArray[np.bool_],
    valid_mask: NDArray[np.bool_],
    *,
    filters: tuple[SpeckleMethod, ...] = ("boxcar", "lee", "refined_lee", "gamma_map"),
    windows: tuple[int, ...] = (3, 5, 7),
    enl_nominal: float = 4.4,
) -> list[dict[str, Any]]:
    """Evaluate filter x window_size on ENL gain, EPI, JM separability, and boundary blur."""
    vh_lin = db_to_linear(np.nan_to_num(vh_db, nan=-35.0).astype(np.float32))
    w_mask = valid_mask & water_mask
    nw_mask = valid_mask & (~water_mask)

    # Boundary band: 1-pixel morphological boundary around labeled water mask
    dil = binary_dilation(water_mask, iterations=1)
    ero = ~binary_dilation(~water_mask, iterations=1)
    boundary = (dil ^ ero) & valid_mask

    raw_enl = estimate_enl(vh_lin, mask=w_mask if np.count_nonzero(w_mask) > 16 else valid_mask)
    raw_jm = jeffries_matusita_distance(
        vh_db[w_mask].astype(np.float64), vh_db[nw_mask].astype(np.float64)
    )
    raw_bgrad = _boundary_gradient(vh_db, boundary)

    rows: list[dict[str, Any]] = []
    for filt in filters:
        for win in windows:
            filt_lin = apply_speckle_filter(vh_lin, method=filt, window_size=win, enl=enl_nominal)
            filt_db = linear_to_db(filt_lin)
            enl_after = estimate_enl(
                filt_lin, mask=w_mask if np.count_nonzero(w_mask) > 16 else valid_mask
            )
            epi = edge_preservation_index(filt_lin, vh_lin)
            jm_after = jeffries_matusita_distance(
                filt_db[w_mask].astype(np.float64), filt_db[nw_mask].astype(np.float64)
            )
            bgrad_after = _boundary_gradient(filt_db, boundary)
            blur_ratio = 1.0 - (bgrad_after / max(raw_bgrad, 1e-6)) if raw_bgrad > 1e-6 else 0.0
            rows.append(
                {
                    "filter": filt,
                    "window_size": win,
                    "enl_before": round(raw_enl, 3),
                    "enl_after": round(enl_after, 3),
                    "enl_gain": round(enl_after / max(raw_enl, 1e-6), 3),
                    "edge_preservation_index": round(epi, 4),
                    "jm_before": round(raw_jm, 4),
                    "jm_after": round(jm_after, 4),
                    "jm_delta": round(jm_after - raw_jm, 4),
                    "boundary_blur_pct": round(blur_ratio * 100.0, 2),
                }
            )
    return rows
