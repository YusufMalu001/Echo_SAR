"""Tests for terrain/water masks, preprocessing backends A/B/C, QA, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from echo_sar_core.cli import app
from echo_sar_core.errors import EchoSarError
from echo_sar_core.ingest.sen1floods11 import generate_synthetic_chip
from echo_sar_core.masks import (
    compute_hand_mask,
    compute_jrc_permanent_water_mask,
    compute_shadow_layover_mask,
    compute_slope_mask,
)
from echo_sar_core.preprocess import (
    FromScratchNumpyPreprocessor,
    HyP3RTCPreprocessor,
    SNAPGPTPreprocessor,
)
from echo_sar_core.qa import compare_backends_e3b, generate_scene_qc_report

runner = CliRunner()


def test_masks_slope_shadow_hand_jrc() -> None:
    # V-shaped valley DEM draining toward center column x=16
    yy, xx = np.mgrid[0:32, 0:32]
    dem = (np.abs(xx - 16) * 15.0 + (31 - yy) * 0.5).astype(np.float32)

    slope_layer = compute_slope_mask(dem, pixel_size_m=30.0, max_slope_deg=15.0)
    assert slope_layer.mask.dtype == np.bool_
    assert slope_layer.provenance["method"] == "central_difference_gradient"
    assert np.any(slope_layer.mask)

    shadow_layer = compute_shadow_layover_mask(dem, incidence_angle_deg=39.0, pixel_size_m=30.0)
    assert shadow_layer.mask.shape == dem.shape
    assert shadow_layer.provenance["method"] == "dem_incidence_geometry_approx"

    hand_layer = compute_hand_mask(dem, max_hand_m=20.0, stream_accum_threshold=15)
    assert hand_layer.mask.shape == dem.shape
    assert hand_layer.provenance["method"] == "d8_steepest_descent_hand"
    # Valley floor at x=16 must be susceptible (HAND <= 20 m), ridges excluded
    assert bool(hand_layer.mask[16, 16]) is True
    assert bool(hand_layer.mask[16, 0]) is False

    occ = np.zeros((32, 32), dtype=np.float32)
    occ[:, 15:18] = 95.0
    jrc_layer = compute_jrc_permanent_water_mask(occ, min_occurrence_pct=80.0)
    assert np.all(jrc_layer.mask[:, 15:18])
    assert not np.any(jrc_layer.mask[:, 0])


def test_backends_and_qa_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s1_path, _ = generate_synthetic_chip(tmp_path / "in", event="India", chip_id="001", size=64)
    out_dir = tmp_path / "out"

    # Backend C: From-scratch NumPy
    proc_c = FromScratchNumpyPreprocessor()
    scene_c = proc_c.process(s1_path, out_dir, speckle_filter="refined_lee", window_size=5)
    assert scene_c.preprocessing_path == "core_sigma0"
    assert Path(scene_c.cog_path).exists()
    assert scene_c.enl_estimate is not None and scene_c.enl_estimate > 0.0

    # Backend A: HyP3 RTC (cached/offline GeoTIFF path + option verification)
    proc_a = HyP3RTCPreprocessor()
    opts = proc_a.build_rtc_options("S1A_TEST_GRANULE")
    assert opts["radiometry"] == "gamma0"
    assert opts["dem_name"] == "copernicus"
    scene_a = proc_a.process(s1_path, out_dir, speckle_filter="lee", window_size=5)
    assert scene_a.preprocessing_path == "hyp3_rtc"

    # Backend B: SNAP GPT unavailable -> writes XML and raises clear EchoSarError
    monkeypatch.setattr(SNAPGPTPreprocessor, "is_available", staticmethod(lambda: False))
    proc_b = SNAPGPTPreprocessor()
    with pytest.raises(EchoSarError, match="SNAP GPT"):
        proc_b.process(s1_path, out_dir)
    assert (out_dir / f"{s1_path.stem}_snap_graph.xml").exists()

    # QA report (JSON + PNG)
    qc_json, qc_png = generate_scene_qc_report(
        Path(scene_c.cog_path), out_dir / "qc", raw_s1_path=s1_path
    )
    assert qc_json.exists() and qc_png.exists()
    qc_data = json.loads(qc_json.read_text(encoding="utf-8"))
    assert qc_data["geolocation_sanity_ok"] is True

    # E3b comparison
    e3b_json = out_dir / "e3b.json"
    comp = compare_backends_e3b(
        Path(scene_a.cog_path),
        Path(scene_c.cog_path),
        e3b_json,
        label_a="hyp3_rtc",
        label_b="core_sigma0",
    )
    assert e3b_json.exists()
    assert comp["pearson_r"] > 0.9

    # CLI preprocess run, qc, compare-backends
    r1 = runner.invoke(
        app, ["preprocess", "run", str(s1_path), "--output-dir", str(tmp_path / "cli_out")]
    )
    assert r1.exit_code == 0, r1.stdout
    cli_cog = tmp_path / "cli_out" / f"{s1_path.stem}_processed_core_sigma0.tif"

    r2 = runner.invoke(
        app, ["preprocess", "qc", str(cli_cog), "--out-dir", str(tmp_path / "cli_qc")]
    )
    assert r2.exit_code == 0, r2.stdout

    r3 = runner.invoke(
        app,
        [
            "preprocess",
            "compare-backends",
            str(scene_a.cog_path),
            str(scene_c.cog_path),
            "--out-json",
            str(tmp_path / "cli_e3b.json"),
        ],
    )
    assert r3.exit_code == 0, r3.stdout
