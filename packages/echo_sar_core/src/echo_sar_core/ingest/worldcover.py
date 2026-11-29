"""ESA WorldCover 10m v200 COG loader and land-cover context helper."""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.warp import Resampling, reproject

WORLDCOVER_S3_BASE = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map"


def worldcover_tile_url(lat: float, lon: float) -> str:
    """Resolve the 3x3 degree ESA WorldCover 10m v200 tile URL for (lat, lon)."""
    lat_f = int(math.floor(lat / 3.0) * 3)
    lon_f = int(math.floor(lon / 3.0) * 3)
    ns = "N" if lat_f >= 0 else "S"
    ew = "E" if lon_f >= 0 else "W"
    tile = f"ESA_WorldCover_10m_2021_v200_{ns}{abs(lat_f):02d}{ew}{abs(lon_f):03d}_Map.tif"
    return f"/vsicurl/{WORLDCOVER_S3_BASE}/{tile}"


def load_or_cache_worldcover_for_raster(
    ref_raster: Path,
    out_wc: Path,
) -> NDArray[np.int16]:
    """Load cached ESA WorldCover aligned to `ref_raster`, or fetch via /vsicurl/."""
    if out_wc.exists() and out_wc.stat().st_size > 0:
        with rasterio.open(out_wc) as src:
            return cast(NDArray[np.int16], src.read(1).astype(np.int16))

    out_wc.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(ref_raster) as src:
        meta = src.meta.copy()
        bounds = src.bounds
        dst_crs = src.crs
        dst_transform = src.transform
        h, w = src.height, src.width

    url = worldcover_tile_url(bounds.bottom, bounds.left)
    wc_arr = np.zeros((h, w), dtype=np.int16)
    with rasterio.open(url) as wsrc:
        reproject(
            source=rasterio.band(wsrc, 1),
            destination=wc_arr,
            src_transform=wsrc.transform,
            src_crs=wsrc.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.nearest,
        )
    meta.update(count=1, dtype="int16", nodata=0)
    with rasterio.open(out_wc, "w", **meta) as dst:
        dst.write(wc_arr, 1)
    return wc_arr
