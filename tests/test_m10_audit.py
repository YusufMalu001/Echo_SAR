"""M10 Adversarial Audit: 1,000-mask independent metric audit, leakage hunt, & sanity baselines."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import binary_dilation, binary_erosion

from echo_sar_analysis.m6.unet import train_and_eval_unet_loeo
from echo_sar_analysis.validation.loeo import EventSample, run_loeo_tune_and_eval
from echo_sar_analysis.validation.metrics import compute_scene_metrics
from echo_sar_analysis.validation.runner import load_demo_event_samples
from echo_sar_analysis.validation.stats import scene_bootstrap_ci


def _independent_metrics(
    pred: np.ndarray, lbl: np.ndarray, tol: int = 2
) -> tuple[float, float, float, float]:
    """Completely independent reference implementation of IoU, F1, kappa, and Boundary F1."""
    valid = lbl != -1
    y = lbl == 1
    tp = int(np.sum(valid & pred & y))
    fp = int(np.sum(valid & pred & (~y)))
    fn = int(np.sum(valid & (~pred) & y))
    tn = int(np.sum(valid & (~pred) & (~y)))

    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    tot = tp + fp + fn + tn
    if tot > 0:
        po = (tp + tn) / tot
        pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (tot * tot)
        kappa = (po - pe) / (1.0 - pe) if (1.0 - pe) > 1e-12 else 0.0
    else:
        kappa = 1.0

    def _b(m: np.ndarray) -> np.ndarray:
        if not np.any(m):
            return np.zeros_like(m, dtype=bool)
        return m & (~binary_erosion(m, structure=np.ones((3, 3), dtype=bool), border_value=0))

    pb = _b(pred & valid)
    tb = _b(y & valid)
    if not np.any(pb) and not np.any(tb):
        bf1 = 1.0
    elif not np.any(pb) or not np.any(tb):
        bf1 = 0.0
    else:
        st = np.ones((2 * tol + 1, 2 * tol + 1), dtype=bool)
        pr = np.sum(pb & binary_dilation(tb, structure=st)) / np.sum(pb)
        rc = np.sum(tb & binary_dilation(pb, structure=st)) / np.sum(tb)
        bf1 = (2 * pr * rc) / (pr + rc) if (pr + rc) > 0 else 0.0

    return iou, f1, kappa, bf1


def test_audit_1000_random_masks_metric_parity() -> None:
    rng = np.random.default_rng(2026)
    for _ in range(1000):
        lbl = rng.choice([-1, 0, 1], size=(16, 16), p=[0.15, 0.55, 0.30]).astype(np.int64)
        pred = rng.random((16, 16)) > 0.6
        got = compute_scene_metrics(pred, lbl, ignore_value=-1, boundary_tolerance_px=2)
        iou, f1, kappa, bf1 = _independent_metrics(pred, lbl, tol=2)
        assert got["iou"] == pytest.approx(iou, abs=1e-5)
        assert got["f1"] == pytest.approx(f1, abs=1e-5)
        assert got["kappa"] == pytest.approx(kappa, abs=1e-5)
        assert got["boundary_f1"] == pytest.approx(bf1, abs=1e-5)


def test_audit_sanity_baselines_on_demo_events() -> None:
    samples = load_demo_event_samples()
    rng = np.random.default_rng(42)

    all_water_ious, all_land_ious, rand_ious = [], [], []
    for s in samples:
        all_water_ious.append(
            compute_scene_metrics(np.ones_like(s.label_raw, dtype=bool), s.label_raw)["iou"]
        )
        all_land_ious.append(
            compute_scene_metrics(np.zeros_like(s.label_raw, dtype=bool), s.label_raw)["iou"]
        )
        rand_pred = rng.random(s.label_raw.shape) > 0.5
        rand_ious.append(compute_scene_metrics(rand_pred, s.label_raw)["iou"])

    aw_m, _ = scene_bootstrap_ci(all_water_ious, seed=42)
    al_m, _ = scene_bootstrap_ci(all_land_ious, seed=42)
    rn_m, _ = scene_bootstrap_ci(rand_ious, seed=42)

    assert al_m == 0.0
    assert aw_m < 0.25
    assert rn_m < 0.25


def test_audit_leakage_paths_fail_loudly() -> None:
    def _ev(name: str, seed: int) -> EventSample:
        rng = np.random.default_rng(seed)
        lbl = np.zeros((32, 32), dtype=np.int64)
        lbl[8:20, 8:20] = 1
        vh = np.where(lbl == 1, -22.0, -13.0).astype(np.float32) + rng.normal(
            0.0, 1.0, size=(32, 32)
        ).astype(np.float32)
        return EventSample(event=name, vv_db=vh + 6.0, vh_db=vh, label_raw=lbl)

    samples = [_ev("India_demo", 1), _ev("Ghana_demo", 2), _ev("Bolivia_demo", 3)]
    seen: set[str] = set()
    res = run_loeo_tune_and_eval(
        samples,
        held_out_event="Bolivia_demo",
        candidate_methods=("otsu",),
        candidate_filters=("none",),
        seen_tuning_events=seen,
    )
    assert "Bolivia_demo" not in seen
    assert "Bolivia_demo" not in res["train_events"]

    with pytest.raises(AssertionError, match="leakage"):
        run_loeo_tune_and_eval(
            samples,
            held_out_event="Bolivia_demo",
            candidate_methods=("otsu",),
            candidate_filters=("none",),
            seen_tuning_events={"Bolivia_demo"},
        )

    unet_res = train_and_eval_unet_loeo(
        samples, held_out_event="Bolivia_demo", epochs=2, patch_size=32, mc_passes=2
    )
    assert "Bolivia_demo" not in unet_res["train_events"]
