"""Publication-quality matplotlib figures with config hash in every filename."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from numpy.typing import NDArray

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def config_hash(cfg: dict[str, Any]) -> str:
    """Return deterministic 8-char SHA-256 prefix for a figure/experiment config."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:8]


def set_pub_style() -> None:
    """Apply consistent publication-grade matplotlib styling."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_class_distributions(
    water_vh: NDArray[np.float32],
    not_water_vh: NDArray[np.float32],
    out_dir: Path,
    cfg: dict[str, Any],
) -> Path:
    """Plot water vs. non-water VH backscatter histograms."""
    set_pub_style()
    h = config_hash(cfg)
    out_path = out_dir / f"m3_class_distributions_{h}.png"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(
        water_vh[np.isfinite(water_vh)],
        bins=45,
        density=True,
        alpha=0.65,
        color="#1f77b4",
        label="Water (Label=1)",
    )
    ax.hist(
        not_water_vh[np.isfinite(not_water_vh)],
        bins=45,
        density=True,
        alpha=0.55,
        color="#ff7f0e",
        label="Not Water (Label=0)",
    )
    ax.set_xlabel("VH Backscatter (dB)")
    ax.set_ylabel("Probability Density")
    ax.set_title(f"Class Backscatter Distributions ({cfg.get('event', 'Demo')})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_separability_bars(
    pol_results: dict[str, Any],
    out_dir: Path,
    cfg: dict[str, Any],
) -> Path:
    """Plot Jeffries-Matusita separability across VV, VH, VH-VV, VV-VH."""
    set_pub_style()
    h = config_hash(cfg)
    out_path = out_dir / f"m3_polarization_separability_{h}.png"
    out_dir.mkdir(parents=True, exist_ok=True)

    channels = list(pol_results["channels"].keys())
    jms = [pol_results["channels"][c]["jeffries_matusita"] for c in channels]

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(channels, jms, color=["#2ca02c", "#1f77b4", "#9467bd", "#8c564b"])
    ax.set_ylim(0.0, 2.1)
    ax.set_ylabel("Jeffries-Matusita Distance (0–2)")
    ax.set_title(f"Polarization Water Separability ({cfg.get('event', 'Demo')})")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_e2_speckle_tradeoff(
    e2_rows: list[dict[str, Any]],
    out_dir: Path,
    cfg: dict[str, Any],
) -> Path:
    """Plot E2 ENL gain vs. boundary blur across filters & window sizes."""
    set_pub_style()
    h = config_hash(cfg)
    out_path = out_dir / f"m3_e2_speckle_tradeoff_{h}.png"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    filters = sorted({r["filter"] for r in e2_rows})
    for filt in filters:
        sub = [r for r in e2_rows if r["filter"] == filt]
        x = [r["enl_gain"] for r in sub]
        y = [r["boundary_blur_pct"] for r in sub]
        ax.plot(x, y, marker="o", label=filt)
        for r in sub:
            ax.annotate(
                f"{r['window_size']}x{r['window_size']}",
                (r["enl_gain"], r["boundary_blur_pct"]),
                fontsize=8,
            )
    ax.set_xlabel("ENL Gain Ratio (After / Before)")
    ax.set_ylabel("Labeled Boundary Gradient Blur (%)")
    ax.set_title(f"E2 Speckle Trade-off: ENL Gain vs. Boundary Blur ({cfg.get('event', 'Demo')})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_variogram(
    lags: list[int],
    semivars: list[float],
    out_dir: Path,
    cfg: dict[str, Any],
) -> Path:
    """Plot empirical spatial variogram."""
    set_pub_style()
    h = config_hash(cfg)
    out_path = out_dir / f"m3_variogram_{h}.png"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(lags, semivars, marker="s", color="#d62728")
    ax.set_xlabel("Spatial Lag (pixels)")
    ax.set_ylabel("Semivariance (dB²)")
    ax.set_title(f"Empirical Variogram ({cfg.get('event', 'Demo')})")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
