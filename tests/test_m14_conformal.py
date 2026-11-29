"""Unit tests for M14 conformal prediction under shift, ACI, CRC, selective prediction, and AL."""

from __future__ import annotations

import numpy as np

from echo_sar_analysis.m14.conformal_v2 import (
    AdaptiveConformalInference,
    binary_entropy,
    conformal_predict_sets,
    crc_recall_calibrate,
    eval_conformal_coverage,
    mondrian_conformal_calibrate,
    risk_coverage_curve,
    split_conformal_calibrate,
    weighted_conformal_calibrate,
)


def test_split_and_mondrian_conformal_synthetic() -> None:
    """Verify split and Mondrian conformal achieve >= 1-alpha on exchangeable data."""
    rng = np.random.default_rng(42)
    n = 2000
    y = rng.integers(0, 2, size=n)
    p = np.where(y == 1, rng.beta(4, 1.5, size=n), rng.beta(1.5, 4, size=n))

    q = split_conformal_calibrate(p[:1000], y[:1000], alpha=0.10)
    cov, size = eval_conformal_coverage(*conformal_predict_sets(p[1000:], q)[:2], y[1000:])
    assert cov >= 0.87
    assert 0.8 <= size <= 2.0

    q0, q1 = mondrian_conformal_calibrate(p[:1000], y[:1000], alpha=0.10)
    inc0, inc1, _ = conformal_predict_sets(p[1000:], q0, q1)
    cov0 = float(np.mean(inc0[y[1000:] == 0]))
    cov1 = float(np.mean(inc1[y[1000:] == 1]))
    assert cov0 >= 0.86 and cov1 >= 0.86


def test_weighted_cp_and_aci_under_shift() -> None:
    """Verify Weighted CP (Tibshirani 2019) and ACI (Gibbs & Candes 2021) under shift."""
    rng = np.random.default_rng(42)
    # Covariate shift: source X ~ N(0,1), target X ~ N(1.5,1), noise increases with |X|
    x_cal = rng.normal(0.0, 1.0, size=(1500, 1))
    y_cal = (x_cal[:, 0] + rng.normal(0, 0.5, size=1500) > 0).astype(int)
    p_cal = 1.0 / (1.0 + np.exp(-x_cal[:, 0]))

    x_tgt = rng.normal(1.5, 1.0, size=(1000, 1))
    y_tgt = (x_tgt[:, 0] + rng.normal(0, 1.5, size=1000) > 0).astype(int)
    p_tgt = 1.0 / (1.0 + np.exp(-x_tgt[:, 0]))

    q_w = weighted_conformal_calibrate(x_cal, p_cal, y_cal, x_tgt, alpha=0.10, seed=42)
    cov_w, _ = eval_conformal_coverage(*conformal_predict_sets(p_tgt, q_w)[:2], y_tgt)
    assert cov_w > 0.70

    aci = AdaptiveConformalInference(alpha_target=0.10, gamma=0.10, alpha_t=0.10)
    # If observed error is 0.30 (> 0.10), alpha_t should decrease to make sets larger
    new_alpha = aci.step(0.30)
    assert new_alpha < 0.10


def test_crc_recall_and_selective_prediction() -> None:
    """Verify CRC bounds FNR and selective prediction reduces risk at lower coverage."""
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=1500)
    p = np.where(y == 1, rng.beta(4, 1.5, size=1500), rng.beta(1.5, 4, size=1500))

    lam = crc_recall_calibrate(p[:750], y[:750], target_fnr=0.10)
    fnr_test = float(np.mean(p[750:][y[750:] == 1] < lam))
    assert fnr_test <= 0.13

    ent = binary_entropy(p[750:])
    covs, risks, aurc = risk_coverage_curve(p[750:], y[750:], ent)
    assert risks[0] <= risks[-1] + 0.05
    assert 0.0 <= aurc <= 1.0
