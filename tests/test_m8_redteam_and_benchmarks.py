"""M8 Red-Team regression tests: adversarial inputs, misaligned scenes, extreme nodata."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from echo_sar_core.detect.detectors import DetectorConfig, build_detector
from echo_sar_core.errors import ExcessiveNodataError, IncompatiblePairError, InvalidCRSError
from echo_sar_core.ingest.validators import validate_pair_compatibility, validate_raster_tile
from echo_sar_core.schemas import SceneMetadata


def _scene(
    sid: str, orbit: str, rel: int, bbox: tuple[float, float, float, float]
) -> SceneMetadata:
    return SceneMetadata(
        scene_id=sid,
        provider="cdse_stac",
        acquisition_time=datetime(2020, 7, 1, tzinfo=UTC),
        orbit_direction=orbit,  # type: ignore[arg-type]
        relative_orbit=rel,
        bbox_wgs84=bbox,
    )


def test_redteam_misaligned_and_mixed_orbit_pairs() -> None:
    pre = _scene("pre", "DESCENDING", 150, (90.0, 25.0, 91.0, 26.0))
    # 1. Mixed orbit direction
    with pytest.raises(IncompatiblePairError):
        validate_pair_compatibility(pre, _scene("p1", "ASCENDING", 150, (90.0, 25.0, 91.0, 26.0)))
    # 2. Mixed relative orbit
    with pytest.raises(IncompatiblePairError):
        validate_pair_compatibility(pre, _scene("p2", "DESCENDING", 77, (90.0, 25.0, 91.0, 26.0)))
    # 3. Misaligned non-overlapping scenes
    with pytest.raises(IncompatiblePairError):
        validate_pair_compatibility(pre, _scene("p3", "DESCENDING", 150, (95.0, 25.0, 96.0, 26.0)))


def test_redteam_wrong_crs_and_extreme_nodata(tmp_path: Path) -> None:
    bad_crs = tmp_path / "utm.tif"
    with rasterio.open(
        bad_crs,
        "w",
        driver="GTiff",
        height=16,
        width=16,
        count=2,
        dtype="float32",
        crs="EPSG:32646",
        transform=from_origin(500000.0, 2900000.0, 10.0, 10.0),
    ) as dst:
        dst.write(np.full((2, 16, 16), -15.0, dtype=np.float32))
    with pytest.raises(InvalidCRSError):
        validate_raster_tile(bad_crs, expected_crs="EPSG:4326")

    extreme_nan = tmp_path / "nan99.tif"
    arr = np.full((2, 32, 32), np.nan, dtype=np.float32)
    arr[:, 0, 0] = -15.0
    with rasterio.open(
        extreme_nan,
        "w",
        driver="GTiff",
        height=32,
        width=32,
        count=2,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(0.0, 10.0, 0.0001, 0.0001),
        nodata=np.nan,
    ) as dst:
        dst.write(arr)
    with pytest.raises(ExcessiveNodataError):
        validate_raster_tile(extreme_nan, max_nodata_ratio=0.5)


def test_redteam_adversarial_all_nan_and_extreme_outliers() -> None:
    nan_img = np.full((32, 32), np.nan, dtype=np.float32)
    valid_none = np.zeros((32, 32), dtype=bool)
    for method in ("otsu", "hsba", "gmm_mrf", "kittler_illingworth", "dist_fit"):
        out = build_detector(DetectorConfig(method=method)).detect(nan_img, nan_img, valid_none)  # type: ignore[arg-type]
        assert not np.any(out.mask)

    # Extreme +100 dB / -100 dB outliers must not produce NaN confidence or crash
    adv = np.full((32, 32), -15.0, dtype=np.float32)
    adv[0, 0] = 100.0
    adv[1, 1] = -100.0
    out2 = build_detector(DetectorConfig(method="hsba")).detect(
        adv, adv, np.ones((32, 32), dtype=bool)
    )
    assert np.all(np.isfinite(out2.confidence))
