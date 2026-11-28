"""Tests for M6 U-Net, ECE/conformal uncertainty, detector agreement, and experiments."""

from __future__ import annotations

import numpy as np

from echo_sar_analysis.m6.experiments import (
    run_e5_terrain_ablation,
    run_e7_robustness,
    run_e9_e13_optical_and_ts,
)
from echo_sar_analysis.m6.uncertainty import (
    compute_ece_and_reliability,
    ensemble_detector_agreement,
    evaluate_conformal_sets,
    split_conformal_calibrate,
)
from echo_sar_analysis.m6.unet import train_and_eval_unet_loeo
from echo_sar_analysis.validation.loeo import EventSample


def _make_sample(name: str, seed: int) -> EventSample:
    rng = np.random.default_rng(seed)
    lbl = np.zeros((48, 48), dtype=np.int64)
    lbl[12:32, 12:32] = 1
    vh = np.where(lbl == 1, -22.0, -13.0).astype(np.float32) + rng.normal(
        0.0, 1.0, size=(48, 48)
    ).astype(np.float32)
    vv = (vh + 6.0).astype(np.float32)
    pre_vh = np.full((48, 48), -13.0, dtype=np.float32)
    return EventSample(
        event=name, vv_db=vv, vh_db=vh, label_raw=lbl, pre_vv_db=pre_vh + 6.0, pre_vh_db=pre_vh
    )


def test_unet_loeo_and_mc_dropout() -> None:
    samples = [
        _make_sample(ev, i) for i, ev in enumerate(["India_demo", "Ghana_demo", "Bolivia_demo"])
    ]
    res = train_and_eval_unet_loeo(
        samples, held_out_event="Bolivia_demo", epochs=6, patch_size=48, mc_passes=3, seed=42
    )
    assert res["test_metrics"]["iou"] >= 0.0
    assert res["mean_prob"].shape == (48, 48)
    assert float(np.mean(res["mc_std"])) >= 0.0


def test_ece_conformal_and_ensemble_agreement() -> None:
    rng = np.random.default_rng(7)
    lbl = np.zeros((64, 64), dtype=np.int64)
    lbl[16:48, 16:48] = 1
    probs = np.where(lbl == 1, 0.85, 0.15).astype(np.float32)
    probs = np.clip(probs + rng.normal(0.0, 0.05, size=(64, 64)), 0.01, 0.99).astype(np.float32)

    rel = compute_ece_and_reliability(probs, lbl)
    assert 0.0 <= rel["ece"] <= 0.25

    q_hat = split_conformal_calibrate(probs, lbl, alpha=0.10)
    cset = evaluate_conformal_sets(probs, lbl, q_hat)
    assert cset["empirical_coverage"] >= 0.88

    s = _make_sample("Ens", 5)
    # Add higher noise so detectors disagree on ambiguous pixels
    noisy_vh = (s.vh_db + rng.normal(0.0, 2.5, size=s.vh_db.shape)).astype(np.float32)
    ens = ensemble_detector_agreement(s.vv_db, noisy_vh, s.label_raw)
    assert ens["accuracy_when_unanimous"] >= ens["accuracy_when_split"]


def test_e5_e7_e9_e13() -> None:
    samples = [_make_sample(ev, i) for i, ev in enumerate(["India_demo", "Bolivia_demo"])]
    e5 = run_e5_terrain_ablation(samples, seed=42)
    assert len(e5) >= 6

    e7 = run_e7_robustness(seed=42)
    assert len(e7) >= 10

    e9 = run_e9_e13_optical_and_ts(samples, seed=42)
    assert e9["optical_crossover_cloud_pct"] is not None
    assert len(e9["e13_ts_vs_pairwise"]) == 3
