"""Integrity and pair-compatibility validators raising typed errors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.errors import RasterioIOError
from shapely.geometry import box

from echo_sar_core.errors import (
    CorruptTileError,
    ExcessiveNodataError,
    IncompatiblePairError,
    InvalidCRSError,
    MissingPolarizationError,
)
from echo_sar_core.ingest.downloader import verify_checksum
from echo_sar_core.schemas import SceneMetadata


def validate_raster_tile(
    path: Path,
    *,
    expected_sha256: str | None = None,
    max_nodata_ratio: float = 0.5,
    expected_crs: str | None = None,
    required_polarizations: tuple[str, ...] = (),
) -> dict[str, object]:
    """Validate raster integrity, CRS/transform, nodata ratio, and polarizations."""
    if not path.exists() or path.stat().st_size == 0:
        raise CorruptTileError(
            f"Tile missing or empty: {path}",
            remediation="Re-download or regenerate the tile before processing.",
        )

    if expected_sha256 is not None:
        verify_checksum(path, expected_sha256=expected_sha256)

    try:
        with rasterio.open(path) as src:
            if src.width <= 0 or src.height <= 0 or src.count <= 0:
                raise CorruptTileError(
                    f"Tile has zero dimensions ({src.count}x{src.height}x{src.width}): {path}",
                    remediation="Re-export or re-download a non-empty GeoTIFF.",
                )

            if src.crs is None:
                raise InvalidCRSError(
                    f"Tile has missing CRS: {path}",
                    remediation="Assign a valid CRS (e.g., EPSG:4326) with gdal_edit/rasterio.",
                )
            if expected_crs is not None and str(src.crs).upper() != expected_crs.upper():
                raise InvalidCRSError(
                    f"CRS mismatch for {path.name}: expected {expected_crs}, got {src.crs}",
                    remediation=f"Reproject {path.name} to {expected_crs} before ingestion.",
                )

            t = src.transform
            if t.a == 0.0 or t.e == 0.0:
                raise InvalidCRSError(
                    f"Degenerate affine transform {t} in {path}",
                    remediation="Fix georeferencing transform with non-zero pixel scale.",
                )

            descriptions = [d.upper() for d in src.descriptions if d]
            for pol in required_polarizations:
                if pol.upper() not in descriptions:
                    raise MissingPolarizationError(
                        f"Required polarization '{pol}' missing in {path.name}: {descriptions}",
                        remediation=f"Ensure {path.name} includes band '{pol}' or drop scene.",
                    )

            data = src.read()
            total = int(data.size)
            if np.issubdtype(data.dtype, np.floating):
                invalid = np.isnan(data) | np.isinf(data)
                if src.nodata is not None and not np.isnan(src.nodata):
                    invalid = invalid | (data == src.nodata)
            else:
                invalid = (
                    (data == src.nodata)
                    if src.nodata is not None
                    else np.zeros_like(data, dtype=bool)
                )

            nodata_ratio = float(np.count_nonzero(invalid)) / float(total)
            if nodata_ratio > max_nodata_ratio:
                raise ExcessiveNodataError(
                    f"Nodata ratio {nodata_ratio:.2%} > {max_nodata_ratio:.2%} in {path.name}",
                    remediation="Discard tile or widen AOI/scene selection to avoid swath borders.",
                )

            return {
                "path": str(path),
                "crs": str(src.crs),
                "shape": (src.count, src.height, src.width),
                "nodata_ratio": round(nodata_ratio, 6),
                "descriptions": list(src.descriptions),
            }
    except (RasterioIOError, OSError) as exc:
        raise CorruptTileError(
            f"Cannot read raster tile {path}: {exc}",
            remediation="File is corrupted or not a valid GeoTIFF; re-download from source.",
        ) from exc


def compute_bbox_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Compute intersection area divided by the smaller bbox area (in [0, 1])."""
    poly_a = box(*a)
    poly_b = box(*b)
    min_area = min(poly_a.area, poly_b.area)
    if min_area <= 0.0:
        return 0.0
    return float(poly_a.intersection(poly_b).area / min_area)


def validate_pair_compatibility(
    pre: SceneMetadata,
    post: SceneMetadata,
    *,
    min_temporal_gap_days: float = 0.0,
    max_temporal_gap_days: float = 365.0,
    min_overlap_fraction: float = 0.5,
) -> float:
    """Verify two SAR scenes are compatible for bi-temporal change detection.

    Returns the spatial overlap fraction in [0, 1].
    """
    if pre.orbit_direction != post.orbit_direction or pre.orbit_direction == "UNKNOWN":
        raise IncompatiblePairError(
            f"Orbit pass mismatch: pre={pre.orbit_direction}, post={post.orbit_direction}",
            remediation="Pair scenes acquired on the same pass direction (ASCENDING/DESCENDING).",
        )

    if (
        pre.relative_orbit is None
        or post.relative_orbit is None
        or pre.relative_orbit != post.relative_orbit
    ):
        raise IncompatiblePairError(
            f"Relative orbit mismatch: pre={pre.relative_orbit}, post={post.relative_orbit}",
            remediation="Filter catalog search by matching relative_orbit before pairing.",
        )

    gap_days = (post.acquisition_time - pre.acquisition_time).total_seconds() / 86400.0
    if gap_days < min_temporal_gap_days or gap_days > max_temporal_gap_days:
        raise IncompatiblePairError(
            (
                f"Temporal gap {gap_days:.2f}d outside "
                f"[{min_temporal_gap_days}, {max_temporal_gap_days}]d"
            ),
            remediation="Select a pre-flood scene within the configured temporal baseline bounds.",
        )

    overlap = compute_bbox_overlap(pre.bbox_wgs84, post.bbox_wgs84)
    if overlap < min_overlap_fraction:
        raise IncompatiblePairError(
            f"Spatial overlap {overlap:.2%} below threshold {min_overlap_fraction:.2%}",
            remediation="Choose scenes covering the same AOI or reduce min_overlap_fraction.",
        )

    return overlap
