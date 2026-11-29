"""Regression and unit tests for M10 v2 foundation (terrain guard, metric policy, stats v2, ceiling)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from echo_sar_analysis.validation.ceiling import (
    boundary_tolerance_oracle_sweep,
    hand_vs_weak_agreement,
    label_dilation_erosion_oracle,
)
from echo_sar_analysis.validation.loeo import EventSample, evaluate_config_on_sample
from echo_sar_analysis.validation.metrics import (
    compute_pooled_event_metrics,
    compute_scene_metrics_v2,
)
from echo_sar_analysis.validation.stats_v2 import (
    bayesian_signed_rank,
    estimate_variogram_range_px,
    event_bootstrap_ci,
    mixed_effects_method_comparison,
    power_analysis_paired_iou,
    spatial_block_bootstrap_ci,
)
from echo_sar_core.detect.detectors import DetectorConfig
from echo_sar_core.errors import MissingTerrainLayerError


def test_terrain_layer_guard_fails_when_missing() -> None:
    """Evaluation with require_terrain_layers=True must fail loudly if DEM/JRC are absent."""
    vv = np.full((32, 32), -12.0, dtype=np.float32)
    vh = np.full((32, 32), -18.0, dtype=np.float32)
    lbl = np.zeros((32, 32), dtype=np.int64)
    lbl[:10, :10] = 1
    sample = EventSample(event="TestEv", vv_db=vv, vh_db=vh, label_raw=lbl)

    with pytest.raises(MissingTerrainLayerError):
        evaluate_config_on_sample(
            sample,
            DetectorConfig(method="otsu", seed=42),
            require_terrain_layers=True,
        )


def test_metric_policy_v2_near_empty_and_pooling() -> None:
    """Near-empty chips (<0.5% pos) mask IoU/F1 as NaN and report false_alarm_area_km2."""
    lbl_empty = np.zeros((100, 100), dtype=np.int64)
    lbl_empty[0, :10] = 1  # 0.1% positive (< 0.5%)
    pred_empty = np.zeros((100, 100), dtype=bool)
    pred_empty[10:20, 10:20] = True  # 100 FP pixels = 0.01 km2

    m = compute_scene_metrics_v2(pred_empty, lbl_empty, min_pos_fraction=0.005)
    assert m["is_near_empty"] == 1.0
    assert np.isnan(m["iou"])
    assert np.isnan(m["f1"])
    assert np.isclose(m["false_alarm_area_km2"], 0.01)
    assert "boundary_f1_1px" in m and "boundary_f1_5px" in m

    # Pooled event metrics still include near-empty chip counts alongside a larger chip
    lbl_big = np.zeros((100, 100), dtype=np.int64)
    lbl_big[:50, :50] = 1
    pred_big = np.zeros((100, 100), dtype=bool)
    pred_big[:50, :50] = True
    pooled = compute_pooled_event_metrics([(pred_empty, lbl_empty), (pred_big, lbl_big)])
    assert 0.90 < pooled["iou"] < 1.0
    assert pooled["n_chips"] == 2.0


def test_stats_v2_suite() -> None:
    """Verify event bootstrap, variogram spatial block bootstrap, LMM, Bayesian, and power."""
    rng = np.random.default_rng(42)
    m, ci = event_bootstrap_ci(np.array([0.4, 0.5, 0.6, 0.7]), seed=42)
    assert np.isclose(m, 0.55)
    assert ci[0] <= m <= ci[1]

    field = rng.normal(0.0, 1.0, size=(64, 64)).astype(np.float32)
    vario = estimate_variogram_range_px(field, seed=42)
    assert 16 <= vario["range_px"] <= 128

    pred = np.zeros((64, 64), dtype=bool)
    pred[:32, :32] = True
    truth = pred.copy()
    truth[:32, 30:34] = True
    valid = np.ones((64, 64), dtype=bool)
    sbb_iou, sbb_ci = spatial_block_bootstrap_ci(
        pred, truth, valid, block_size_px=vario["range_px"], n_boot=100, seed=42
    )
    assert sbb_ci[0] <= sbb_iou <= sbb_ci[1]

    df = pd.DataFrame(
        {
            "event": ["E1", "E2", "E3", "E4"] * 2,
            "method": ["static_db"] * 4 + ["hsba"] * 4,
            "iou": [0.40, 0.45, 0.50, 0.55, 0.52, 0.58, 0.62, 0.68],
        }
    )
    lmm = mixed_effects_method_comparison(df, baseline_method="static_db")
    assert len(lmm) == 1
    assert lmm[0]["delta_estimate"] > 0.10
    assert lmm[0]["p_holm"] < 0.05

    bsr = bayesian_signed_rank(
        np.array([0.52, 0.58, 0.62, 0.68]),
        np.array([0.40, 0.45, 0.50, 0.55]),
        rope=0.01,
        n_mc=500,
        seed=42,
    )
    assert np.isclose(bsr["p_a_gt_b"] + bsr["p_rope"] + bsr["p_b_gt_a"], 1.0, atol=1e-2)
    assert bsr["p_a_gt_b"] > 0.8

    pwr = power_analysis_paired_iou(np.array([0.05, 0.10, 0.02, 0.08]), target_delta=0.05)
    assert pwr["required_n_events"] >= 3


def test_label_noise_ceiling_estimators() -> None:
    """Verify dilation/erosion oracle, boundary sweep, and hand-vs-weak agreement."""
    lbl = np.zeros((64, 64), dtype=np.int64)
    lbl[16:48, 16:48] = 1
    oracle = label_dilation_erosion_oracle([lbl], radii=(1, 2))
    assert 0.5 < oracle["mean_jitter_1px_iou"] < 1.0
    assert oracle["mean_jitter_2px_iou"] < oracle["mean_jitter_1px_iou"]

    pred = lbl == 1
    sweep = boundary_tolerance_oracle_sweep([pred], [lbl], tolerances=(0, 1, 2))
    assert sweep["relaxed_iou_0px"] == 1.0
    assert sweep["boundary_f1_2px"] == 1.0

    agr = hand_vs_weak_agreement([lbl], [lbl])
    assert agr["hand_vs_weak_iou"] == 1.0
