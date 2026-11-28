"""Tests for integrity validators, injected faults, and pair-compatibility properties."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import rasterio
from hypothesis import given
from hypothesis import strategies as st
from rasterio.transform import Affine, from_origin

from echo_sar_core.errors import (
    ChecksumMismatchError,
    CorruptTileError,
    ExcessiveNodataError,
    IncompatiblePairError,
    InvalidCRSError,
    MissingPolarizationError,
)
from echo_sar_core.ingest.sen1floods11 import generate_synthetic_chip, load_chip, load_split_csv
from echo_sar_core.ingest.validators import (
    compute_bbox_overlap,
    validate_pair_compatibility,
    validate_raster_tile,
)
from echo_sar_core.schemas import SceneMetadata


def _make_scene(
    scene_id: str,
    dt: datetime,
    *,
    orbit_dir: str = "DESCENDING",
    rel_orbit: int = 150,
    bbox: tuple[float, float, float, float] = (90.0, 25.0, 92.0, 27.0),
) -> SceneMetadata:
    return SceneMetadata(
        scene_id=scene_id,
        provider="cdse_stac",
        acquisition_time=dt,
        orbit_direction=orbit_dir,  # type: ignore[arg-type]
        relative_orbit=rel_orbit,
        polarizations=["VV", "VH"],
        bbox_wgs84=bbox,
    )


def test_validate_corrupt_and_empty_tile(tmp_path: Path) -> None:
    empty = tmp_path / "empty.tif"
    empty.write_bytes(b"")
    with pytest.raises(CorruptTileError):
        validate_raster_tile(empty)

    corrupt = tmp_path / "corrupt.tif"
    corrupt.write_bytes(b"not a geotiff at all")
    with pytest.raises(CorruptTileError):
        validate_raster_tile(corrupt)


def test_validate_missing_vh_and_bad_crs_and_excessive_nodata(tmp_path: Path) -> None:
    # 1. Missing VH (only VV)
    vv_only = tmp_path / "vv_only.tif"
    transform = from_origin(0.0, 10.0, 0.01, 0.01)
    with rasterio.open(
        vv_only,
        "w",
        driver="GTiff",
        height=16,
        width=16,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(np.zeros((16, 16), dtype=np.float32), 1)
        dst.set_band_description(1, "VV")

    with pytest.raises(MissingPolarizationError):
        validate_raster_tile(vv_only, required_polarizations=("VV", "VH"))

    # 2. CRS mismatch
    with pytest.raises(InvalidCRSError):
        validate_raster_tile(vv_only, expected_crs="EPSG:32646")

    # 3. Missing CRS
    no_crs = tmp_path / "no_crs.tif"
    with rasterio.open(
        no_crs,
        "w",
        driver="GTiff",
        height=16,
        width=16,
        count=1,
        dtype="float32",
        transform=Affine.scale(0.01, -0.01),
    ) as dst:
        dst.write(np.zeros((16, 16), dtype=np.float32), 1)
    with pytest.raises(InvalidCRSError):
        validate_raster_tile(no_crs)

    # 4. Excessive nodata (>50% NaNs)
    high_nan = tmp_path / "high_nan.tif"
    arr = np.full((16, 16), np.nan, dtype=np.float32)
    arr[:2, :2] = -15.0
    with rasterio.open(
        high_nan,
        "w",
        driver="GTiff",
        height=16,
        width=16,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=np.nan,
    ) as dst:
        dst.write(arr, 1)
    with pytest.raises(ExcessiveNodataError):
        validate_raster_tile(high_nan, max_nodata_ratio=0.5)

    # 5. Checksum mismatch
    with pytest.raises(ChecksumMismatchError):
        validate_raster_tile(vv_only, expected_sha256="0" * 64)


def test_pair_compatibility_faults() -> None:
    t0 = datetime(2020, 5, 16, tzinfo=UTC)
    t1 = datetime(2020, 7, 27, tzinfo=UTC)

    pre = _make_scene("pre", t0, orbit_dir="DESCENDING", rel_orbit=150)
    post_ok = _make_scene("post_ok", t1, orbit_dir="DESCENDING", rel_orbit=150)
    assert validate_pair_compatibility(pre, post_ok) == pytest.approx(1.0)

    # Mismatched orbit direction
    post_asc = _make_scene("post_asc", t1, orbit_dir="ASCENDING", rel_orbit=150)
    with pytest.raises(IncompatiblePairError):
        validate_pair_compatibility(pre, post_asc)

    # Mismatched relative orbit
    post_rel = _make_scene("post_rel", t1, orbit_dir="DESCENDING", rel_orbit=77)
    with pytest.raises(IncompatiblePairError):
        validate_pair_compatibility(pre, post_rel)

    # Temporal gap out of bounds
    with pytest.raises(IncompatiblePairError):
        validate_pair_compatibility(pre, post_ok, max_temporal_gap_days=30.0)

    # Insufficient spatial overlap
    post_far = _make_scene("post_far", t1, bbox=(100.0, 10.0, 102.0, 12.0))
    with pytest.raises(IncompatiblePairError):
        validate_pair_compatibility(pre, post_far)


@given(
    rel_orbit=st.integers(min_value=1, max_value=175),
    gap_days=st.floats(min_value=1.0, max_value=180.0, allow_nan=False, allow_infinity=False),
    dx=st.floats(min_value=0.0, max_value=0.4, allow_nan=False, allow_infinity=False),
)
def test_pair_compatibility_property_valid_pairs(
    rel_orbit: int, gap_days: float, dx: float
) -> None:
    t0 = datetime(2020, 1, 1, tzinfo=UTC)
    t1 = t0 + timedelta(days=gap_days)
    pre = _make_scene("pre", t0, rel_orbit=rel_orbit, bbox=(0.0, 0.0, 2.0, 2.0))
    post = _make_scene("post", t1, rel_orbit=rel_orbit, bbox=(dx, 0.0, 2.0 + dx, 2.0))
    overlap = validate_pair_compatibility(
        pre, post, min_temporal_gap_days=0.5, max_temporal_gap_days=181.0, min_overlap_fraction=0.5
    )
    assert 0.5 <= overlap <= 1.0
    assert compute_bbox_overlap(pre.bbox_wgs84, pre.bbox_wgs84) == pytest.approx(1.0)


def test_sen1floods11_synthetic_and_split_csv(tmp_path: Path) -> None:
    csv_file = tmp_path / "split.csv"
    csv_file.write_text("Ghana_103272_S1Hand.tif,Ghana_103272_LabelHand.tif\n", encoding="utf-8")
    pairs = load_split_csv(csv_file)
    assert pairs == [("Ghana_103272_S1Hand.tif", "Ghana_103272_LabelHand.tif")]

    s1_path, lbl_path = generate_synthetic_chip(tmp_path, event="India", chip_id="001", size=64)
    chip, s1_arr, lbl_arr = load_chip(s1_path, label_path=lbl_path, split="test")
    assert chip.event == "India"
    assert chip.s1_shape == (2, 64, 64)
    assert chip.band_names == ("VV", "VH")
    assert s1_arr.shape == (2, 64, 64)
    assert lbl_arr is not None and lbl_arr.shape == (64, 64)
