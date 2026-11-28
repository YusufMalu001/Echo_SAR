"""Post-processing: morphological cleaning, MMU, hole filling, components, and mask exclusion."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import binary_closing, binary_fill_holes, binary_opening, label

BoolArray = NDArray[np.bool_]


def postprocess_flood_mask(
    mask: BoolArray,
    *,
    morph_kernel_size: int = 3,
    min_mapping_unit_px: int = 9,
    fill_holes: bool = True,
    hand_mask: BoolArray | None = None,
    slope_mask: BoolArray | None = None,
    shadow_mask: BoolArray | None = None,
    permanent_water_mask: BoolArray | None = None,
) -> tuple[BoolArray, dict[str, int | float]]:
    """Clean a binary flood mask and compute connected-component statistics.

    Exclusion semantics:
    - ``hand_mask``: True = flood-susceptible (keep where True).
    - ``slope_mask``: True = steep slope (exclude where True).
    - ``shadow_mask``: True = radar shadow/layover (exclude where True).
    - ``permanent_water_mask``: True = permanent water (exclude where True for *new* flood).
    """
    out = mask.copy().astype(np.bool_)

    if hand_mask is not None:
        out &= hand_mask
    if slope_mask is not None:
        out &= ~slope_mask
    if shadow_mask is not None:
        out &= ~shadow_mask
    if permanent_water_mask is not None:
        out &= ~permanent_water_mask

    if morph_kernel_size >= 2:
        struct = np.ones((morph_kernel_size, morph_kernel_size), dtype=bool)
        out = binary_opening(out, structure=struct)
        out = binary_closing(out, structure=struct)

    if fill_holes:
        out = binary_fill_holes(out)

    labeled, num_features = label(out)
    if min_mapping_unit_px > 1 and num_features > 0:
        counts = np.bincount(labeled.ravel())
        keep = counts >= min_mapping_unit_px
        keep[0] = False
        out = keep[labeled]
        labeled, num_features = label(out)

    total_px = int(np.count_nonzero(out))
    if num_features > 0:
        comp_sizes = np.bincount(labeled.ravel())[1:]
        largest_px = int(np.max(comp_sizes))
        mean_px = round(float(np.mean(comp_sizes)), 2)
    else:
        largest_px = 0
        mean_px = 0.0

    stats: dict[str, int | float] = {
        "n_components": int(num_features),
        "total_flood_px": total_px,
        "largest_component_px": largest_px,
        "mean_component_px": mean_px,
    }
    return out.astype(np.bool_), stats
