"""Pydantic v2 data contracts for ECHO-SAR ingestion and processing."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class SceneQuery(BaseModel):
    """Unified query parameters for Sentinel-1 catalog searches."""

    aoi_geojson: dict[str, Any] | None = None
    bbox_wgs84: tuple[float, float, float, float] | None = None
    start_date: datetime
    end_date: datetime
    orbit_direction: Literal["ASCENDING", "DESCENDING"] | None = None
    relative_orbit: int | None = None
    polarization: str | None = None
    product_type: Literal["GRD", "SLC"] = "GRD"
    max_results: int = Field(default=10, ge=1, le=200)


class SceneMetadata(BaseModel):
    """Normalized metadata extracted from CDSE STAC, ASF Search, or local GeoTIFFs."""

    scene_id: str
    provider: Literal["cdse_stac", "asf", "sen1floods11", "synthetic"]
    sensor: str = "Sentinel-1"
    acquisition_time: datetime
    orbit_direction: Literal["ASCENDING", "DESCENDING", "UNKNOWN"] = "UNKNOWN"
    relative_orbit: int | None = None
    polarizations: list[str] = Field(default_factory=list)
    instrument_mode: str = "IW"
    incidence_angle_range: tuple[float, float] | None = None
    pixel_spacing_m: tuple[float, float] | None = None
    crs: str = "EPSG:4326"
    product_version: str | None = None
    processing_baseline: str | None = None
    bbox_wgs84: tuple[float, float, float, float]
    size_bytes: int | None = None
    download_url: str | None = None
    checksum_sha256: str | None = None
    checksum_md5: str | None = None


class ManifestAsset(BaseModel):
    """Single cached file entry inside a reproducible event manifest."""

    scene_id: str
    role: str
    url: str
    local_path: str
    sha256: str
    size_bytes: int


class SceneManifest(BaseModel):
    """Reproducible manifest for an ingested flood event."""

    event_name: str
    retrieval_date: datetime
    query: SceneQuery | None = None
    scenes: list[SceneMetadata] = Field(default_factory=list)
    assets: list[ManifestAsset] = Field(default_factory=list)
    synthetic_fallback: bool = False


class Sen1Floods11Chip(BaseModel):
    """Typed representation of a Sen1Floods11 512x512 chip."""

    event: str
    chip_id: str
    split: Literal["train", "valid", "test", "unknown"] = "unknown"
    s1_path: str
    label_path: str | None = None
    weak_label_path: str | None = None
    s1_shape: tuple[int, int, int]
    crs: str
    band_names: tuple[str, ...]
    units: str = "dB"
    nodata_value: float | None = None
    label_codes: dict[int, str] = Field(
        default_factory=lambda: {-1: "no_data", 0: "not_water", 1: "water"}
    )


class ProcessedScene(BaseModel):
    """Contract for preprocessed SAR scenes (M2+)."""

    manifest_id: str
    preprocessing_path: Literal["sen1floods11_default", "hyp3_rtc", "snap_rtc", "core_sigma0"]
    speckle_filter: str
    window_size: int
    crs: str
    resolution_m: float
    bands: list[str]
    cog_path: str
    zarr_group: str | None = None
    enl_estimate: float | None = None


class ChangeResult(BaseModel):
    """Contract for flood extent / change detection outputs (M2+)."""

    result_id: str
    post_scene_id: str
    pre_scene_id: str | None = None
    method: str
    hand_threshold_m: float | None = None
    jrc_gsw_masked: bool = False
    mask_cog_path: str
    score_cog_path: str | None = None
    probability_cog_path: str | None = None
    conformal_alpha: float | None = None
    flooded_area_km2: float
    runtime_seconds: float
    parameters: dict[str, Any] = Field(default_factory=dict)
    component_stats: dict[str, int | float] = Field(default_factory=dict)


class ValidationReport(BaseModel):
    """Contract for experiment validation outputs (M2+)."""

    experiment_id: str
    git_sha: str
    manifest_hash: str
    n_scenes: int
    metrics: dict[str, float]
    bootstrap_ci_95: dict[str, tuple[float, float]]
    wilcoxon_pvalues: dict[str, float] = Field(default_factory=dict)
    synthetic_fallback_used: bool = False
