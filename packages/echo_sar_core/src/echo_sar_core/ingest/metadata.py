"""Metadata extraction from CDSE STAC, ASF Search, and local GeoTIFFs."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import rasterio

from echo_sar_core.schemas import SceneMetadata


def _parse_dt(value: str) -> datetime:
    cleaned = value.replace("Z", "+00:00")
    dt = datetime.fromisoformat(cleaned)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _normalize_orbit(val: str | None) -> Literal["ASCENDING", "DESCENDING", "UNKNOWN"]:
    if not val:
        return "UNKNOWN"
    up = val.upper()
    if up == "ASCENDING":
        return "ASCENDING"
    if up == "DESCENDING":
        return "DESCENDING"
    return "UNKNOWN"


def extract_from_cdse_item(item: dict[str, Any]) -> SceneMetadata:
    """Extract normalized SceneMetadata from a CDSE STAC item dict."""
    props: dict[str, Any] = item.get("properties", {})
    bbox_raw = item.get("bbox", [-180.0, -90.0, 180.0, 90.0])
    bbox = (float(bbox_raw[0]), float(bbox_raw[1]), float(bbox_raw[2]), float(bbox_raw[3]))

    inc = props.get("view:incidence_angle")
    inc_range = (float(inc), float(inc)) if inc is not None else None

    az_sp = props.get("sar:pixel_spacing_azimuth")
    rg_sp = props.get("sar:pixel_spacing_range")
    spacing = (float(rg_sp), float(az_sp)) if az_sp is not None and rg_sp is not None else None

    assets: dict[str, Any] = item.get("assets", {})
    product_asset = assets.get("Product", {})
    download_url = product_asset.get("href")

    sw = props.get("processing:software")
    baseline = str(sw) if sw is not None else None

    return SceneMetadata(
        scene_id=str(item["id"]),
        provider="cdse_stac",
        sensor=str(props.get("constellation", "sentinel-1")),
        acquisition_time=_parse_dt(str(props["datetime"])),
        orbit_direction=_normalize_orbit(props.get("sat:orbit_state")),
        relative_orbit=int(props["sat:relative_orbit"])
        if props.get("sat:relative_orbit") is not None
        else None,
        polarizations=[str(p) for p in props.get("sar:polarizations", [])],
        instrument_mode=str(props.get("sar:instrument_mode", "IW")),
        incidence_angle_range=inc_range,
        pixel_spacing_m=spacing,
        crs="EPSG:4326",
        product_version=str(props["processing:version"])
        if props.get("processing:version") is not None
        else None,
        processing_baseline=baseline,
        bbox_wgs84=bbox,
        download_url=str(download_url) if download_url else None,
    )


def extract_from_asf_props(
    props: dict[str, Any],
    bbox_wgs84: tuple[float, float, float, float] = (-180.0, -90.0, 180.0, 90.0),
) -> SceneMetadata:
    """Extract normalized SceneMetadata from an ASF Search properties dict."""
    pol_raw = str(props.get("polarization", ""))
    pols = [p.strip() for p in pol_raw.split("+") if p.strip()]
    size_val = props.get("bytes")
    return SceneMetadata(
        scene_id=str(props["sceneName"]),
        provider="asf",
        sensor=str(props.get("platform", "Sentinel-1")),
        acquisition_time=_parse_dt(str(props["startTime"])),
        orbit_direction=_normalize_orbit(props.get("flightDirection")),
        relative_orbit=int(props["pathNumber"]) if props.get("pathNumber") is not None else None,
        polarizations=pols,
        instrument_mode=str(props.get("beamModeType", "IW")),
        pixel_spacing_m=(10.0, 10.0),
        crs="EPSG:4326",
        product_version=None,
        processing_baseline=str(props.get("processingLevel", "")),
        bbox_wgs84=bbox_wgs84,
        size_bytes=int(size_val) if size_val is not None else None,
        download_url=str(props["url"]) if props.get("url") else None,
        checksum_md5=str(props["md5sum"]) if props.get("md5sum") else None,
    )


def extract_from_geotiff(path: Path) -> dict[str, Any]:
    """Inspect a local GeoTIFF for CRS, shape, resolution, band names, and nodata."""
    with rasterio.open(path) as src:
        return {
            "driver": src.driver,
            "crs": str(src.crs) if src.crs else None,
            "shape": (src.count, src.height, src.width),
            "dtype": str(src.dtypes[0]) if src.dtypes else None,
            "nodata": src.nodata,
            "resolution": src.res,
            "bounds": tuple(src.bounds),
            "descriptions": src.descriptions,
        }
