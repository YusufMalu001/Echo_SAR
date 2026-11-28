"""Cross-application change detection (burn-scar / landslide) reusing M4 engine."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from echo_sar_core.detect.detectors import DetectorConfig, build_detector
from echo_sar_core.detect.postprocess import postprocess_flood_mask
from echo_sar_core.speckle import generate_synthetic_speckle, linear_to_db

FloatArray = NDArray[np.float32]


def run_cross_app_burn_scar_demo(seed: int = 42) -> dict[str, Any]:
    """Reuse M4 ChangeDetector (log_ratio_otsu, gamma_glrt_cfar, gmm_mrf) on burn-scar drop.

    Demonstrates what transfers directly (log-ratio, Gamma GLRT, GMM-MRF, MMU postprocess)
    vs. what requires domain adaptation (burn scars / landslides can exhibit mixed positive/
    negative backscatter changes depending on moisture and canopy loss).
    """
    size = 96
    yy, xx = np.mgrid[0:size, 0:size]
    scar_truth = ((yy - 48) ** 2 + (xx - 48) ** 2) <= 18**2

    pre_lin = np.full((size, size), 0.14, dtype=np.float32)  # healthy forest VH
    post_lin = np.where(scar_truth, 0.045, 0.14).astype(np.float32)  # canopy loss -> VH drop

    pre_vh = linear_to_db(generate_synthetic_speckle(pre_lin, looks=4.4, seed=seed))
    post_vh = linear_to_db(generate_synthetic_speckle(post_lin, looks=4.4, seed=seed + 1))
    valid = np.ones((size, size), dtype=bool)

    scores: dict[str, float] = {}
    for method in ("log_ratio_otsu", "gamma_glrt_cfar", "gmm_mrf"):
        det = build_detector(DetectorConfig(method=method))
        out = det.detect(post_vh + 5.0, post_vh, valid, pre_vv_db=pre_vh + 5.0, pre_vh_db=pre_vh)
        clean, _ = postprocess_flood_mask(out.mask, morph_kernel_size=3, min_mapping_unit_px=9)
        inter = float(np.count_nonzero(clean & scar_truth))
        union = float(np.count_nonzero(clean | scar_truth))
        scores[method] = round(inter / max(union, 1.0), 4)

    return {
        "application": "burn_scar_canopy_loss",
        "transferred_components": [
            "log_ratio_otsu",
            "gamma_glrt_cfar",
            "gmm_mrf",
            "postprocess_flood_mask (MMU + morphology)",
        ],
        "adaptation_needed": (
            "Burn scars/landslides can show backscatter increase under wet soil or "
            "decrease under canopy loss; bidirectional |log-ratio| is needed in general."
        ),
        "iou_by_method": scores,
    }
