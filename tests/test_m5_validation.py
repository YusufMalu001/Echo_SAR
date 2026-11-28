"""Tests for M5 validation metrics, sklearn parity, stats, LOEO leakage guard, and determinism."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    jaccard_score,
    precision_score,
    recall_score,
)

from echo_sar_analysis.validation.errors import render_error_atlas, stratify_fp_fn
from echo_sar_analysis.validation.loeo import EventSample, run_loeo_tune_and_eval
from echo_sar_analysis.validation.metrics import compute_scene_metrics
from echo_sar_analysis.validation.runner import run_m5_suite
from echo_sar_analysis.validation.stats import (
    holm_bonferroni,
    paired_wilcoxon,
    scene_bootstrap_ci,
)


def test_metrics_hand_computed_toy_with_ignore() -> None:
    # 3x3 grid; bottom-right pixel is ignore (-1)
    # Valid 8 pixels: TP=2, FP=1, FN=1, TN=4
    lbl = np.array(
        [
            [1, 1, 0],
            [1, 0, 0],
            [0, 0, -1],
        ],
        dtype=np.int64,
    )
    pred = np.array(
        [
            [True, True, True],  # 2 TP, 1 FP
            [False, False, False],  # 1 FN, 2 TN
            [False, False, True],  # 2 TN, 1 ignored
        ],
        dtype=bool,
    )
    m = compute_scene_metrics(pred, lbl, ignore_value=-1)
    assert m["n_valid_px"] == 8.0
    assert m["precision"] == pytest.approx(2.0 / 3.0, abs=1e-5)
    assert m["recall"] == pytest.approx(2.0 / 3.0, abs=1e-5)
    assert m["f1"] == pytest.approx(2.0 / 3.0, abs=1e-5)
    assert m["iou"] == pytest.approx(0.5, abs=1e-5)
    assert m["overall_accuracy"] == pytest.approx(0.75, abs=1e-5)
    assert m["omission_error"] == pytest.approx(1.0 / 3.0, abs=1e-5)
    assert m["commission_error"] == pytest.approx(1.0 / 3.0, abs=1e-5)
    assert m["flooded_area_error_pct"] == pytest.approx(0.0, abs=1e-4)


def test_metrics_match_scikit_learn() -> None:
    rng = np.random.default_rng(123)
    lbl = rng.choice([-1, 0, 1], size=(64, 64), p=[0.1, 0.7, 0.2]).astype(np.int64)
    pred = rng.random((64, 64)) > 0.75

    m = compute_scene_metrics(pred, lbl, ignore_value=-1)
    valid = lbl != -1
    y_true = (lbl[valid] == 1).astype(int)
    y_pred = pred[valid].astype(int)

    assert m["precision"] == pytest.approx(precision_score(y_true, y_pred), abs=1e-5)
    assert m["recall"] == pytest.approx(recall_score(y_true, y_pred), abs=1e-5)
    assert m["f1"] == pytest.approx(f1_score(y_true, y_pred), abs=1e-5)
    assert m["iou"] == pytest.approx(jaccard_score(y_true, y_pred), abs=1e-5)
    assert m["overall_accuracy"] == pytest.approx(accuracy_score(y_true, y_pred), abs=1e-5)
    assert m["kappa"] == pytest.approx(cohen_kappa_score(y_true, y_pred), abs=1e-5)


def test_stats_bootstrap_wilcoxon_holm() -> None:
    a = [0.60, 0.65, 0.70, 0.72, 0.68, 0.74]
    b = [0.50, 0.55, 0.58, 0.60, 0.54, 0.62]
    mean_a, (lo, hi) = scene_bootstrap_ci(a, n_boot=500, seed=42)
    assert lo < mean_a < hi

    w = paired_wilcoxon(a, b)
    assert w["p_value"] < 0.05
    assert w["rank_biserial_r"] == pytest.approx(1.0)

    adj = holm_bonferroni([0.01, 0.04, 0.03])
    assert adj == [0.03, 0.06, 0.06]


def _make_event(name: str, seed: int) -> EventSample:
    rng = np.random.default_rng(seed)
    lbl = np.zeros((48, 48), dtype=np.int64)
    lbl[12:32, 12:32] = 1
    vh = np.where(lbl == 1, -22.0, -13.0).astype(np.float32) + rng.normal(
        0.0, 1.0, size=(48, 48)
    ).astype(np.float32)
    vv = (vh + 6.0).astype(np.float32)
    pre_vh = np.full((48, 48), -13.0, dtype=np.float32)
    pre_vv = (pre_vh + 6.0).astype(np.float32)
    return EventSample(
        event=name, vv_db=vv, vh_db=vh, label_raw=lbl, pre_vv_db=pre_vv, pre_vh_db=pre_vh
    )


def test_loeo_no_test_leakage_and_error_atlas(tmp_path: Path) -> None:
    samples = [
        _make_event(ev, i) for i, ev in enumerate(["India_demo", "Ghana_demo", "Bolivia_demo"])
    ]
    seen: set[str] = set()
    res = run_loeo_tune_and_eval(
        samples,
        held_out_event="Bolivia_demo",
        candidate_methods=("static_db", "otsu"),
        candidate_filters=("none",),
        seen_tuning_events=seen,
    )
    assert "Bolivia_demo" not in seen
    assert set(res["train_events"]) == {"India_demo", "Ghana_demo"}

    # Must fail loudly if held-out event leaks into tuning set
    leaky = {"Bolivia_demo"}
    with pytest.raises(AssertionError, match="leakage"):
        run_loeo_tune_and_eval(
            samples,
            held_out_event="Bolivia_demo",
            candidate_methods=("otsu",),
            candidate_filters=("none",),
            seen_tuning_events=leaky,
        )

    # Error stratification + atlas rendering
    s0 = samples[0]
    pred = s0.vh_db <= -18.0
    strata = stratify_fp_fn(pred, s0.label_raw, vh_db=s0.vh_db)
    assert "overall" in strata and "vh_lt_m22" in strata
    atlas = render_error_atlas(
        [
            {
                "event": s0.event,
                "method": "static_db",
                "iou": 0.8,
                "vh_db": s0.vh_db,
                "label_raw": s0.label_raw,
                "pred": pred,
            }
        ],
        tmp_path / "atlas.png",
    )
    assert atlas.exists()


def test_m5_suite_byte_identical_parquet(tmp_path: Path) -> None:
    samples = [
        _make_event(ev, i) for i, ev in enumerate(["India_demo", "Ghana_demo", "Bolivia_demo"])
    ]
    p1 = tmp_path / "run1" / "res.parquet"
    p2 = tmp_path / "run2" / "res.parquet"
    run_m5_suite(
        samples,
        out_parquet=p1,
        out_md=tmp_path / "run1" / "M5.md",
        figures_dir=tmp_path / "run1" / "figs",
        seed=42,
    )
    run_m5_suite(
        samples,
        out_parquet=p2,
        out_md=tmp_path / "run2" / "M5.md",
        figures_dir=tmp_path / "run2" / "figs",
        seed=42,
    )
    assert p1.read_bytes() == p2.read_bytes()
