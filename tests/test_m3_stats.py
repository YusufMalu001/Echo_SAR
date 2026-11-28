"""Tests for M3 statistical analysis, synthetic parameter recovery, and report CLI."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from echo_sar_analysis.stats.distributions import (
    analyze_polarization_and_incidence,
    cohens_d_with_ci,
    fit_gamma,
    fit_k_distribution,
    fit_lognormal,
    hartigan_dip_test,
    jeffries_matusita_distance,
)
from echo_sar_analysis.stats.spatial import (
    empirical_variogram,
    glcm_features,
    local_variance_map,
    morans_i,
)
from echo_sar_analysis.stats.temporal import (
    build_temporal_stack,
    compute_robust_baseline,
    fit_harmonic_baseline,
)
from echo_sar_core.cli import app

runner = CliRunner()


def test_synthetic_distribution_parameter_recovery() -> None:
    rng = np.random.default_rng(42)

    # Gamma recovery
    g_samples = rng.gamma(shape=4.4, scale=0.05, size=5000)
    sh, sc = fit_gamma(g_samples)
    assert abs(sh - 4.4) / 4.4 < 0.1
    assert abs(sc - 0.05) / 0.05 < 0.1

    # Lognormal recovery
    ln_samples = np.exp(rng.normal(loc=-2.0, scale=0.5, size=5000))
    mu, sig = fit_lognormal(ln_samples)
    assert abs(mu - (-2.0)) < 0.05
    assert abs(sig - 0.5) < 0.05

    # K-distribution recovery (texture ~ Gamma(alpha=3.0, 1/3.0), speckle ~ Gamma(4.4, 1/4.4))
    mu_true = 0.2
    alpha_true = 3.0
    texture = rng.gamma(shape=alpha_true, scale=1.0 / alpha_true, size=8000)
    speckle = rng.gamma(shape=4.4, scale=1.0 / 4.4, size=8000)
    k_samples = mu_true * texture * speckle
    k_alpha, k_mu = fit_k_distribution(k_samples, looks=4.4)
    assert abs(k_mu - mu_true) < 0.02
    assert 1.5 < k_alpha < 5.0


def test_bimodality_separability_and_incidence() -> None:
    rng = np.random.default_rng(7)
    unimodal = rng.normal(0.0, 1.0, size=600)
    bimodal = np.concatenate([rng.normal(-18.0, 1.0, size=300), rng.normal(-8.0, 1.0, size=300)])

    _, p_uni = hartigan_dip_test(unimodal, n_boot=100, seed=7)
    _, p_bi = hartigan_dip_test(bimodal, n_boot=100, seed=7)
    assert p_uni > 0.1
    assert p_bi < 0.05

    jm_sep = jeffries_matusita_distance(bimodal[:300], bimodal[300:])
    assert jm_sep > 1.8
    d_val, ci = cohens_d_with_ci(bimodal[:300], bimodal[300:], n_boot=100, seed=7)
    assert d_val < -5.0
    assert ci[0] < d_val < ci[1]

    # Incidence dependence check
    inc = np.linspace(30.0, 45.0, 64, dtype=np.float32)
    inc_2d = np.broadcast_to(inc[None, :], (64, 64)).copy()
    water = np.zeros((64, 64), dtype=bool)
    water[:32, :] = True
    valid = np.ones((64, 64), dtype=bool)
    vh = np.where(water, -22.0 - 0.15 * (inc_2d - 35.0), -11.0).astype(np.float32)
    vv = np.where(water, -15.0, -7.0).astype(np.float32)
    pol = analyze_polarization_and_incidence(vv, vh, water, valid, incidence_deg=inc_2d, seed=7)
    assert pol["best_channel"] in ("VV", "VH", "VH_minus_VV", "VV_minus_VH")
    assert pol["vh_incidence_slope_db_per_deg"]["water"] < -0.1


def test_spatial_and_temporal_xarray() -> None:
    rng = np.random.default_rng(12)
    yy, xx = np.mgrid[0:32, 0:32]
    smooth = (yy + xx).astype(np.float32)
    noise = rng.normal(0.0, 1.0, size=(32, 32)).astype(np.float32)

    assert morans_i(smooth) > 0.8
    assert abs(morans_i(noise)) < 0.2

    lags, sv = empirical_variogram(smooth, max_lag=10, n_lags=5)
    assert sv[-1] > sv[0]
    assert local_variance_map(smooth).shape == (32, 32)
    glcm = glcm_features(smooth)
    assert glcm["entropy"] > 0.0

    t0 = datetime(2020, 1, 1, tzinfo=UTC)
    times = [t0 + timedelta(days=12 * i) for i in range(6)]
    arrs = [rng.normal(-12.0, 0.5, size=(16, 16)).astype(np.float32) for _ in range(5)]
    flood = rng.normal(-12.0, 0.5, size=(16, 16)).astype(np.float32)
    flood[:8, :8] = -24.0
    arrs.append(flood)

    stack = build_temporal_stack(arrs, times)
    robust = compute_robust_baseline(stack)
    assert float(np.mean(robust["z_score"].values[-1, :8, :8])) < -5.0

    harm = fit_harmonic_baseline(stack)
    assert "anomaly_z" in harm


def test_cli_analyze_stats_synthetic(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifests" / "India_syn.json"
    data_dir = tmp_path / "data"
    out_md = tmp_path / "docs" / "results" / "M3_stats.md"
    fig_dir = tmp_path / "docs" / "results" / "figures"

    r1 = runner.invoke(
        app,
        [
            "ingest",
            "manifest",
            "--event-name",
            "India_syn",
            "--out-path",
            str(manifest_path),
            "--data-dir",
            str(data_dir),
            "--sen1floods11-chip",
            "India_000001",
            "--synthetic-fallback",
        ],
    )
    assert r1.exit_code == 0, r1.stdout

    r2 = runner.invoke(
        app,
        [
            "analyze",
            "stats",
            "--event",
            "India_syn",
            "--manifests-dir",
            str(tmp_path / "manifests"),
            "--data-dir",
            str(data_dir),
            "--out-md",
            str(out_md),
            "--figures-dir",
            str(fig_dir),
        ],
    )
    assert r2.exit_code == 0, r2.stdout
    assert out_md.exists()
    assert len(list(fig_dir.glob("*.png"))) == 4
