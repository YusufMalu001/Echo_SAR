"""Unit tests for M15 hydrology, FwDET depth, exposure, GeoPackage, and PDF reports."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
from rasterio.transform import from_bounds

from echo_sar_analysis.m15.impact import (
    compute_exposure_for_mask,
    write_flood_geopackage,
    write_impact_pdf_report,
)
from echo_sar_core.hydrology import (
    estimate_flood_depth_fwdet,
    hand_flood_prior,
    hydrologic_connectivity_filter,
)


def test_hydrology_connectivity_and_fwdet_depth() -> None:
    """Verify HAND prior, connectivity filter, and FwDET depth estimation."""
    dem = np.full((64, 64), 20.0, dtype=np.float32)
    dem[20:44, 20:44] = 10.0
    dem[28:36, 28:36] = 8.0

    prior = hand_flood_prior(dem)
    assert prior.shape == (64, 64)
    assert 0.0 <= float(prior.min()) <= float(prior.max()) <= 1.0

    flood = np.zeros((64, 64), dtype=bool)
    flood[22:42, 22:42] = True  # Main low-lying flood body
    flood[2:5, 2:5] = True  # 9-px isolated upland artifact

    jrc = np.zeros((64, 64), dtype=bool)
    jrc[30:34, 30:34] = True
    filtered, stats = hydrologic_connectivity_filter(flood, dem, jrc_perm=jrc, min_isolated_px=25)
    assert not np.any(filtered[2:5, 2:5])
    assert np.all(filtered[22:42, 22:42])
    assert stats["px_removed"] == 9

    depth_res = estimate_flood_depth_fwdet(filtered, dem)
    assert depth_res.validation_status == "UNVALIDATED"
    assert depth_res.mean_depth_m > 0.0
    assert depth_res.p95_depth_m >= depth_res.mean_depth_m


def test_exposure_geopackage_and_pdf_export(tmp_path: Path) -> None:
    """Verify exposure metrics, valid OGC GeoPackage tables, and PDF export."""
    dem = np.full((32, 32), 15.0, dtype=np.float32)
    dem[8:24, 8:24] = 12.0
    mask = np.zeros((32, 32), dtype=bool)
    mask[8:24, 8:24] = True
    pop = np.full((32, 32), 0.5, dtype=np.float32)
    wc = np.full((32, 32), 40, dtype=np.int16)

    exp, dep = compute_exposure_for_mask(mask, dem, population_per_px=pop, worldcover=wc)
    assert exp.exposed_population > 0.0
    assert exp.flooded_cropland_km2 > 0.0

    tf = from_bounds(92.0, 26.0, 92.05, 26.05, 32, 32)
    gpkg = write_flood_geopackage(mask, tf, tmp_path / "test.gpkg", event_name="TestEv")
    assert gpkg.exists() and gpkg.stat().st_size > 0
    conn = sqlite3.connect(gpkg)
    cnt = conn.execute("SELECT COUNT(*) FROM flood_extent").fetchone()[0]
    conn.close()
    assert cnt >= 1

    summary = {
        "reference_strength": "STRONG",
        "flooded_area_km2": {"mean": exp.flooded_area_km2, "min": exp.flooded_area_km2 * 0.8, "max": exp.flooded_area_km2 * 1.2},
        "exposed_population": {"mean": exp.exposed_population, "min": exp.exposed_population * 0.8, "max": exp.exposed_population * 1.2},
        "flooded_cropland_km2": {"mean": exp.flooded_cropland_km2, "min": 0.0, "max": exp.flooded_cropland_km2 * 1.2},
        "flooded_builtup_km2": {"mean": 0.0, "min": 0.0, "max": 0.1},
    }
    pdf = write_impact_pdf_report(
        tmp_path / "test.pdf",
        event_name="TestEv",
        flood_mask=mask,
        depth_m=dep.depth_m,
        impact_summary=summary,
        cfg_hash="abc123",
    )
    assert pdf.exists() and pdf.stat().st_size > 1000
