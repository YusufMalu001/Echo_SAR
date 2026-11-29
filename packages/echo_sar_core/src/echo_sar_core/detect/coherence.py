"""Interferometric coherence loss features and ASF HyP3 InSAR / SNAP graph specs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]


@dataclass(frozen=True)
class CoherenceFeatures:
    """Pre-event baseline, co-event coherence, and coherence loss maps."""

    coh_pre_pre: FloatArray
    coh_pre_post: FloatArray
    coh_loss: FloatArray
    coh_rel_loss: FloatArray


def compute_coherence_loss(
    coh_pre_pre: FloatArray,
    coh_pre_post: FloatArray,
    *,
    eps: float = 1e-3,
) -> CoherenceFeatures:
    """Compute coherence loss relative to pre-event baseline: delta_gamma = gamma_pre - gamma_post."""
    pre = np.clip(np.nan_to_num(coh_pre_pre, nan=0.0), 0.0, 1.0).astype(np.float32)
    post = np.clip(np.nan_to_num(coh_pre_post, nan=0.0), 0.0, 1.0).astype(np.float32)
    loss = (pre - post).astype(np.float32)
    rel_loss = (loss / np.maximum(pre, eps)).astype(np.float32)
    return CoherenceFeatures(
        coh_pre_pre=pre,
        coh_pre_post=post,
        coh_loss=loss,
        coh_rel_loss=rel_loss,
    )


def build_hyp3_insar_job_spec(
    reference_granule: str,
    secondary_granule: str,
    *,
    looks: str = "20x4",
    include_dem: bool = True,
) -> dict[str, Any]:
    """Build a documented ASF HyP3 On-Demand GAMMA InSAR job specification."""
    return {
        "provider": "ASF HyP3",
        "sdk_method": "hyp3_sdk.HyP3.submit_insar_job",
        "reference_granule": reference_granule,
        "secondary_granule": secondary_granule,
        "looks": looks,
        "include_dem": include_dem,
        "expected_outputs": ["_corr.tif", "_wrapped_phase.tif", "_amp.tif", "_dem.tif"],
        "snap_equivalent_graph": [
            "Read (Pre/Post SLC)",
            "TOPSAR-Split",
            "Apply-Orbit-File",
            "Back-Geocoding (Copernicus 30m DEM)",
            "Coherence (10x2 range/azimuth window)",
            "TOPSAR-Deburst",
            "Terrain-Correction (10m EPSG:4326)",
        ],
    }
