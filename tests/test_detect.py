"""Tests for M4 ChangeDetectors, noise monotonicity, determinism, postprocess, and CLI."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from echo_sar_core.cli import app
from echo_sar_core.detect.detectors import DetectorConfig, DetectorMethod, build_detector
from echo_sar_core.detect.postprocess import postprocess_flood_mask
from echo_sar_core.detect.runner import run_detector, sweep_detectors
from echo_sar_core.ingest.sen1floods11 import generate_synthetic_chip
from echo_sar_core.speckle import generate_synthetic_speckle, linear_to_db

runner = CliRunner()


def _make_synthetic_pair(
    looks: float, *, size: int = 80, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create pre/post/stack synthetic scenes with injected flood block."""
    yy, xx = np.mgrid[0:size, 0:size]
    truth_flood = (yy >= 20) & (yy < 55) & (xx >= 20) & (xx < 55)

    land_lin = np.full((size, size), 0.04, dtype=np.float32)
    post_lin_truth = np.where(truth_flood, 0.004, 0.04).astype(np.float32)

    pre_vh = linear_to_db(generate_synthetic_speckle(land_lin, looks=looks, seed=seed))
    post_vh = linear_to_db(generate_synthetic_speckle(post_lin_truth, looks=looks, seed=seed + 1))
    pre_vv = (pre_vh + 6.0).astype(np.float32)
    post_vv = (post_vh + 6.0).astype(np.float32)

    stack = np.stack(
        [
            linear_to_db(generate_synthetic_speckle(land_lin, looks=looks, seed=seed + 10 + i))
            for i in range(4)
        ],
        axis=0,
    )
    return pre_vv, pre_vh, post_vv, post_vh, stack, truth_flood


def _iou(pred: np.ndarray, truth: np.ndarray) -> float:
    inter = float(np.count_nonzero(pred & truth))
    union = float(np.count_nonzero(pred | truth))
    return inter / max(union, 1.0)


@pytest.mark.parametrize(
    "method",
    [
        "static_db",
        "otsu",
        "kittler_illingworth",
        "hsba",
        "dist_fit",
        "log_ratio_otsu",
        "log_ratio_ki",
        "gamma_glrt_cfar",
        "gmm_mrf",
        "timeseries_z",
        "timeseries_student_t",
    ],
)
def test_all_11_detectors_recover_synthetic_flood_and_are_deterministic(
    method: DetectorMethod,
) -> None:
    pre_vv, pre_vh, post_vv, post_vh, stack, truth = _make_synthetic_pair(looks=8.0, seed=42)
    valid = np.ones_like(truth, dtype=bool)
    cfg = DetectorConfig(method=method, vh_thresh_db=-19.0, looks=8.0)

    det1 = build_detector(cfg)
    det2 = build_detector(cfg)
    out1 = det1.detect(
        post_vv, post_vh, valid, pre_vv_db=pre_vv, pre_vh_db=pre_vh, stack_vh_db=stack
    )
    out2 = det2.detect(
        post_vv, post_vh, valid, pre_vv_db=pre_vv, pre_vh_db=pre_vh, stack_vh_db=stack
    )

    np.testing.assert_array_equal(out1.mask, out2.mask)
    np.testing.assert_allclose(out1.score, out2.score)
    clean_mask, stats = postprocess_flood_mask(
        out1.mask, morph_kernel_size=3, min_mapping_unit_px=9
    )
    assert _iou(clean_mask, truth) >= 0.70, f"{method} IoU too low"
    assert stats["n_components"] >= 1


def test_monotonic_quality_as_noise_falls() -> None:
    # As speckle looks increase (noise falls), IoU must improve monotonically
    ious: list[float] = []
    for looks in (1.5, 4.4, 20.0):
        pre_vv, pre_vh, post_vv, post_vh, _, truth = _make_synthetic_pair(looks=looks, seed=99)
        valid = np.ones_like(truth, dtype=bool)
        out = build_detector(DetectorConfig(method="hsba")).detect(
            post_vv, post_vh, valid, pre_vv_db=pre_vv, pre_vh_db=pre_vh
        )
        ious.append(_iou(out.mask, truth))
    assert ious[2] > ious[0]
    assert ious[1] >= ious[0] - 0.01


def test_postprocess_exclusions_and_runtime_benchmark() -> None:
    mask = np.zeros((64, 64), dtype=bool)
    mask[10:30, 10:30] = True
    mask[2, 2] = True  # single-pixel speckle noise

    hand = np.ones_like(mask)
    hand[:15, :] = False  # exclude top rows
    slope = np.zeros_like(mask)
    slope[:, 25:] = True  # exclude right cols

    clean, stats = postprocess_flood_mask(
        mask,
        morph_kernel_size=3,
        min_mapping_unit_px=9,
        hand_mask=hand,
        slope_mask=slope,
    )
    assert not clean[2, 2]
    assert not np.any(clean[:15, :])
    assert not np.any(clean[:, 25:])
    assert stats["n_components"] == 1

    # Runtime benchmark: 512x512 HSBA must finish well under 2 seconds on CPU
    big = np.full((512, 512), -12.0, dtype=np.float32)
    big[100:250, 100:250] = -24.0
    t0 = time.perf_counter()
    build_detector(DetectorConfig(method="hsba")).detect(big, big, np.ones((512, 512), dtype=bool))
    assert (time.perf_counter() - t0) < 2.0


def test_runner_sweep_and_cli(tmp_path: Path) -> None:
    post_s1, lbl = generate_synthetic_chip(tmp_path / "in", event="India", chip_id="002", size=64)
    pre_s1, _ = generate_synthetic_chip(tmp_path / "in", event="India", chip_id="001", size=64)
    out_dir = tmp_path / "out"

    cfg_yaml = tmp_path / "cfg.yaml"
    cfg_yaml.write_text(yaml.safe_dump({"method": "hsba", "min_mapping_unit_px": 9}))

    r1 = runner.invoke(
        app,
        [
            "detect",
            "run",
            str(post_s1),
            "--out-dir",
            str(out_dir),
            "--config",
            str(cfg_yaml),
        ],
    )
    assert r1.exit_code == 0, r1.stdout
    assert '"method": "hsba"' in r1.stdout

    r2 = runner.invoke(
        app,
        [
            "detect",
            "sweep",
            str(post_s1),
            "--out-dir",
            str(tmp_path / "sweep"),
            "--pre-path",
            str(pre_s1),
            "--label-path",
            str(lbl),
        ],
    )
    assert r2.exit_code == 0, r2.stdout
    assert (tmp_path / "sweep" / "sweep_summary.json").exists()
    assert (tmp_path / "sweep" / f"{post_s1.stem}_comparison.png").exists()

    # Direct runner check
    res = run_detector(DetectorConfig(method="otsu"), post_s1, tmp_path / "direct")
    assert Path(res.mask_cog_path).exists()
    results, fig = sweep_detectors(
        [DetectorConfig(method="otsu"), DetectorConfig(method="gmm_mrf")],
        post_s1,
        tmp_path / "sw2",
    )
    assert len(results) == 2 and fig is not None
