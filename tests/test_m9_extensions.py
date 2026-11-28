"""Tests for M9 maritime CFAR, TinyShipDetectorNet, ONNX FP32/INT8, cross-app, and API flags."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from echo_sar_api.main import app
from echo_sar_core.detect.cross_app import run_cross_app_burn_scar_demo
from echo_sar_core.maritime.cfar import (
    ca_cfar,
    cluster_ship_detections,
    generate_synthetic_maritime_scene,
    two_param_cfar,
)
from echo_sar_core.maritime.learned import export_and_benchmark_onnx, train_tiny_ship_detector

client = TestClient(app)


def test_cfar_and_land_masking() -> None:
    scene = generate_synthetic_maritime_scene(size=128, ship_sizes=(5, 7), seed=42)
    det_ca, score_ca = ca_cfar(scene["intensity"], scene["land_mask"])
    det_2p, _ = two_param_cfar(scene["intensity"], scene["land_mask"], clutter_model="k_dist")

    # Land mask must zero out coast detections
    assert not np.any(det_ca & scene["land_mask"])
    assert not np.any(det_2p & scene["land_mask"])

    ships = cluster_ship_detections(det_2p, score_ca)
    assert len(ships) >= 2


def test_learned_ship_detector_and_onnx_int8(tmp_path: Path) -> None:
    train_scenes = [generate_synthetic_maritime_scene(size=96, seed=i) for i in range(3)]
    test_scene = generate_synthetic_maritime_scene(size=96, seed=99)
    model = train_tiny_ship_detector(train_scenes, epochs=8, seed=42)
    bench = export_and_benchmark_onnx(
        model, test_scene["intensity"], test_scene["gt_mask"], tmp_path / "onnx"
    )
    assert "onnx_fp32" in bench and "onnx_int8" in bench
    assert Path(bench["onnx_fp32"]["path"]).exists()
    assert Path(bench["onnx_int8"]["path"]).exists()
    assert bench["onnx_int8"]["latency_ms"] >= 0.0


def test_cross_app_burn_scar_transfer() -> None:
    res = run_cross_app_burn_scar_demo(seed=42)
    assert res["iou_by_method"]["log_ratio_otsu"] > 0.7


def test_m9_feature_flagged_api_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    r1 = client.post("/maritime/detect?method=two_param_cfar")
    assert r1.status_code == 200
    assert r1.json()["synthetic"] is True

    r2 = client.post("/cross-app/detect")
    assert r2.status_code == 200
    assert r2.json()["application"] == "burn_scar_canopy_loss"

    monkeypatch.setenv("ECHO_SAR_FEATURE_MARITIME", "0")
    assert client.post("/maritime/detect").status_code == 404
    monkeypatch.setenv("ECHO_SAR_FEATURE_CROSS_APP", "0")
    assert client.post("/cross-app/detect").status_code == 404
