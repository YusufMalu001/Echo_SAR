"""Canonical 5-class flood taxonomy and dataset label mappers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray


class FloodClass(IntEnum):
    """Canonical M11 flood taxonomy class IDs."""

    IGNORE = -1
    NON_FLOOD = 0
    OPEN_FLOOD_WATER = 1
    FLOODED_VEGETATION = 2
    FLOODED_URBAN = 3
    PERMANENT_WATER = 4


TAXONOMY_NAMES: dict[int, str] = {
    FloodClass.IGNORE: "ignore",
    FloodClass.NON_FLOOD: "non_flood",
    FloodClass.OPEN_FLOOD_WATER: "open_flood_water",
    FloodClass.FLOODED_VEGETATION: "flooded_vegetation",
    FloodClass.FLOODED_URBAN: "flooded_urban",
    FloodClass.PERMANENT_WATER: "permanent_water",
}


@dataclass(frozen=True)
class TaxonomyMappingResult:
    """Mapped taxonomy array plus lossiness provenance."""

    labels: NDArray[np.int64]
    dataset: str
    is_lossy: bool
    lossy_reason: str


def map_sen1floods11_to_taxonomy(
    label_raw: NDArray[np.integer[Any]],
    *,
    jrc_perm: NDArray[np.integer[Any]] | None = None,
    worldcover: NDArray[np.integer[Any]] | None = None,
) -> TaxonomyMappingResult:
    """Map Sen1Floods11 {-1, 0, 1} (+ optional JRC/WorldCover) onto canonical taxonomy."""
    out = np.full(label_raw.shape, int(FloodClass.IGNORE), dtype=np.int64)
    out[label_raw == 0] = int(FloodClass.NON_FLOOD)
    flood_or_water = label_raw == 1
    out[flood_or_water] = int(FloodClass.OPEN_FLOOD_WATER)

    if worldcover is not None:
        # ESA WorldCover: 10=Tree, 20=Shrub, 30=Grass, 40=Crop, 90=Wetland, 95=Mangroves; 50=Built-up
        veg_mask = np.isin(worldcover, [10, 20, 30, 40, 90, 95])
        urb_mask = worldcover == 50
        out[flood_or_water & veg_mask] = int(FloodClass.FLOODED_VEGETATION)
        out[flood_or_water & urb_mask] = int(FloodClass.FLOODED_URBAN)

    if jrc_perm is not None:
        out[flood_or_water & (jrc_perm == 1)] = int(FloodClass.PERMANENT_WATER)

    return TaxonomyMappingResult(
        labels=out,
        dataset="sen1floods11",
        is_lossy=True,
        lossy_reason="Raw LabelHand is binary water/non-water; vegetation/urban classes require WorldCover context.",
    )


def map_kuro_siwo_to_taxonomy(
    mask_raw: NDArray[np.int_],
    valid_mask: NDArray[np.bool_],
    *,
    worldcover: NDArray[np.int_] | None = None,
) -> TaxonomyMappingResult:
    """Map Kuro Siwo {0: NoWater, 1: PermWater, 2: Flood} onto canonical taxonomy."""
    out = np.full(mask_raw.shape, int(FloodClass.IGNORE), dtype=np.int64)
    out[valid_mask & (mask_raw == 0)] = int(FloodClass.NON_FLOOD)
    out[valid_mask & (mask_raw == 1)] = int(FloodClass.PERMANENT_WATER)
    flood_px = valid_mask & (mask_raw == 2)
    out[flood_px] = int(FloodClass.OPEN_FLOOD_WATER)

    if worldcover is not None:
        veg_mask = np.isin(worldcover, [10, 20, 30, 40, 90, 95])
        urb_mask = worldcover == 50
        out[flood_px & veg_mask] = int(FloodClass.FLOODED_VEGETATION)
        out[flood_px & urb_mask] = int(FloodClass.FLOODED_URBAN)

    return TaxonomyMappingResult(
        labels=out,
        dataset="kuro_siwo",
        is_lossy=True,
        lossy_reason="Kuro Siwo separates permanent water but conflates open/veg/urban flood without WorldCover.",
    )


def map_urbansarfloods_to_taxonomy(
    gt_raw: NDArray[np.floating[Any]] | NDArray[np.integer[Any]],
) -> TaxonomyMappingResult:
    """Map UrbanSARFloods GT {0: non-flood, 1: open flood, 2: urban flood} onto canonical taxonomy."""
    out = np.full(gt_raw.shape, int(FloodClass.IGNORE), dtype=np.int64)
    valid = np.isfinite(gt_raw)
    gt_int = np.where(valid, np.rint(gt_raw).astype(np.int64), -1)
    out[valid & (gt_int == 0)] = int(FloodClass.NON_FLOOD)
    out[valid & (gt_int == 1)] = int(FloodClass.OPEN_FLOOD_WATER)
    out[valid & (gt_int == 2)] = int(FloodClass.FLOODED_URBAN)
    return TaxonomyMappingResult(
        labels=out,
        dataset="urbansarfloods",
        is_lossy=True,
        lossy_reason="UrbanSARFloods separates open vs. urban flood, but omits flooded_vegetation and permanent_water.",
    )
