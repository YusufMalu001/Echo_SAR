"""Increase-in-backscatter detectors for flooded vegetation (double-bounce) and flooded urban (corner reflectors)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from echo_sar_core.detect.taxonomy import FloodClass

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class BrightFloodConfig:
    """Configuration for CFAR-gated positive backscatter-change flood detection."""

    pfa_veg: float = 0.02
    pfa_urban: float = 0.01
    min_delta_vv_db: float = 1.5
    min_delta_vh_db: float = 1.5
    min_ghsl_built_frac: float = 0.15


def detect_bright_floods(
    vv_post_db: FloatArray,
    vh_post_db: FloatArray,
    pre_vv_db: FloatArray,
    pre_vh_db: FloatArray,
    valid_mask: BoolArray,
    *,
    worldcover: NDArray[np.int_] | None = None,
    ghsl_built_frac: FloatArray | None = None,
    config: BrightFloodConfig = BrightFloodConfig(),
) -> dict[str, NDArray[np.bool_] | FloatArray]:
    """Detect flooded vegetation and flooded urban via positive log-ratio/difference CFAR tests.

    Physics:
      - Flooded vegetation: double-bounce increases VV (and/or VV - VH) over vegetated WorldCover classes.
      - Flooded urban: water-wall dihedral corner reflection increases VV (and VV/VH) in built-up areas.
    """
    valid = (
        valid_mask
        & np.isfinite(vv_post_db)
        & np.isfinite(vh_post_db)
        & np.isfinite(pre_vv_db)
        & np.isfinite(pre_vh_db)
    )

    # Positive dB differences (= 10*log10(post/pre) positive log-ratio)
    delta_vv = (vv_post_db - pre_vv_db).astype(np.float32)
    delta_vh = (vh_post_db - pre_vh_db).astype(np.float32)
    # Cross-pol ratio change: (VH - VV)_post - (VH - VV)_pre
    delta_vh_vv = ((vh_post_db - vv_post_db) - (pre_vh_db - pre_vv_db)).astype(np.float32)

    # Land-cover context gates
    if worldcover is not None:
        veg_gate = np.isin(worldcover, [10, 20, 30, 40, 90, 95])
        wc_built = worldcover == 50
    else:
        veg_gate = np.ones_like(valid, dtype=bool)
        wc_built = np.zeros_like(valid, dtype=bool)

    if ghsl_built_frac is not None:
        urban_gate = wc_built | (ghsl_built_frac >= config.min_ghsl_built_frac)
    else:
        urban_gate = wc_built

    # CFAR-style false-alarm thresholds on positive backscatter change
    z_veg = float(stats.norm.ppf(1.0 - config.pfa_veg))
    z_urb = float(stats.norm.ppf(1.0 - config.pfa_urban))

    ref_vals_vv = delta_vv[valid]
    if ref_vals_vv.size > 10:
        # Robust background location/scale via median & MAD
        med_vv = float(np.median(ref_vals_vv))
        mad_vv = float(np.median(np.abs(ref_vals_vv - med_vv))) * 1.4826
        mad_vv = max(mad_vv, 0.5)
    else:
        med_vv, mad_vv = 0.0, 1.0

    thresh_veg = max(config.min_delta_vv_db, med_vv + z_veg * mad_vv)
    thresh_urb = max(config.min_delta_vv_db, med_vv + z_urb * mad_vv)

    # Flooded vegetation: positive VV or VH increase (double-bounce) inside vegetation gate
    flooded_veg = (
        valid
        & veg_gate
        & ((delta_vv >= thresh_veg) | (delta_vh >= max(config.min_delta_vh_db, thresh_veg)))
    )

    # Flooded urban: strong positive VV corner-reflector increase (or negative VH/VV shift) inside urban gate
    flooded_urban = (
        valid
        & urban_gate
        & ((delta_vv >= thresh_urb) | ((delta_vv >= config.min_delta_vv_db) & (delta_vh_vv <= -1.0)))
    )

    class_map = np.zeros(vv_post_db.shape, dtype=np.int64)
    class_map[~valid] = int(FloodClass.IGNORE)
    class_map[flooded_veg] = int(FloodClass.FLOODED_VEGETATION)
    class_map[flooded_urban] = int(FloodClass.FLOODED_URBAN)

    return {
        "flooded_vegetation": flooded_veg,
        "flooded_urban": flooded_urban,
        "class_map": class_map,
        "delta_vv_db": delta_vv,
        "delta_vh_db": delta_vh,
        "delta_vh_vv_db": delta_vh_vv,
    }
