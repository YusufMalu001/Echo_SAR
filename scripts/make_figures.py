"""Generate publication-quality figures for README.md from existing ECHO-SAR results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from echo_sar_analysis.m6.uncertainty import (
    compute_ece_and_reliability,
    ensemble_detector_agreement,
)
from echo_sar_analysis.m6.unet import predict_unet_mc, train_and_eval_unet_loeo
from echo_sar_analysis.validation.loeo import EventSample, evaluate_config_on_sample
from echo_sar_analysis.validation.runner import load_demo_event_samples
from echo_sar_core.detect.detectors import DetectorConfig
from echo_sar_core.detect.thresholding import log_ratio
from echo_sar_core.speckle import apply_speckle_filter, db_to_linear, linear_to_db

# Colorblind-safe Okabe-Ito palette
C_TP = [0.0, 0.62, 0.45]  # #009E73 bluish green
C_FP = [0.84, 0.37, 0.0]  # #D55E00 vermilion
C_FN = [0.0, 0.45, 0.70]  # #0072B2 blue
C_IGN = [0.60, 0.60, 0.60]  # gray


def _set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 200,
            "savefig.dpi": 200,
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _tp_fp_fn_rgb(pred: np.ndarray, lbl: np.ndarray) -> np.ndarray:
    valid = lbl != -1
    truth = lbl == 1
    rgb = np.zeros((*pred.shape, 3), dtype=np.float32)
    rgb[valid & pred & truth] = C_TP
    rgb[valid & pred & (~truth)] = C_FP
    rgb[valid & (~pred) & truth] = C_FN
    rgb[~valid] = C_IGN
    return rgb


def make_hero_flood_panel(bolivia: EventSample, out_dir: Path) -> Path:
    """1. 4-panel hero figure for Bolivia_demo (note: pre-flood VV is SYNTHETIC baseline)."""
    assert bolivia.pre_vv_db is not None and bolivia.pre_vh_db is not None
    lr = log_ratio(db_to_linear(bolivia.pre_vh_db), db_to_linear(bolivia.vh_db))
    pred, _ = evaluate_config_on_sample(
        bolivia, DetectorConfig(method="kittler_illingworth"), speckle_filter="gamma_map"
    )
    ens = ensemble_detector_agreement(bolivia.vv_db, bolivia.vh_db, bolivia.label_raw)
    uncertain = (ens["agreement_map"] > 0.0) & (ens["agreement_map"] < 1.0)

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    axes[0].imshow(bolivia.pre_vv_db, cmap="gray", vmin=-22, vmax=-2)
    axes[0].set_title("Pre-Flood VV (dB)\n[SYNTHETIC Baseline]")

    axes[1].imshow(bolivia.vv_db, cmap="gray", vmin=-22, vmax=-2)
    axes[1].set_title("Post-Flood VV (dB)\n(Bolivia_129334)")

    im2 = axes[2].imshow(lr, cmap="cividis", vmin=-15, vmax=5)
    axes[2].set_title("Log-Ratio Score (dB)\n[SYNTHETIC Pre]")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    overlay = np.zeros((*pred.shape, 3), dtype=np.float32)
    overlay[pred] = C_FN  # flooded extent in colorblind blue
    overlay[uncertain] = [0.90, 0.62, 0.0]  # #E69F00 amber for uncertain/split pixels
    axes[3].imshow(overlay)
    axes[3].set_title("Flood Mask + Uncertainty\n(Blue=Flood, Amber=Split)")

    for ax in axes:
        ax.axis("off")

    out = out_dir / "hero_flood_panel.png"
    fig.suptitle("ECHO-SAR Bolivia_demo Flood Detection Pipeline", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def make_speckle_filter_comparison(india: EventSample, out_dir: Path) -> Path:
    """2. none / refined_lee / gamma_map crops of India_1050276 + edge-profile inset."""
    y0, y1, x0, x1 = 150, 310, 150, 310
    vh_lin = db_to_linear(np.nan_to_num(india.vh_db, nan=-35.0))
    none_db = india.vh_db[y0:y1, x0:x1]
    rlee_db = linear_to_db(apply_speckle_filter(vh_lin, method="refined_lee", window_size=5))[
        y0:y1, x0:x1
    ]
    gmap_db = linear_to_db(apply_speckle_filter(vh_lin, method="gamma_map", window_size=5))[
        y0:y1, x0:x1
    ]

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, img, title in [
        (axes[0], none_db, "Unfiltered (None)"),
        (axes[1], rlee_db, "Refined Lee (5x5)"),
        (axes[2], gmap_db, "Gamma-MAP (5x5)"),
    ]:
        ax.imshow(img, cmap="gray", vmin=-28, vmax=-8)
        ax.axhline(80, color="#E69F00", linestyle="--", linewidth=1.0)
        ax.set_title(title)
        ax.axis("off")

    # Edge-profile transect along row 80 of crop
    xs = np.arange(none_db.shape[1])
    axes[3].plot(xs, none_db[80, :], color="#999999", alpha=0.7, linewidth=1.0, label="None")
    axes[3].plot(xs, rlee_db[80, :], color="#0072B2", linewidth=1.4, label="Refined Lee")
    axes[3].plot(xs, gmap_db[80, :], color="#D55E00", linewidth=1.4, label="Gamma-MAP")
    axes[3].set_xlabel("Pixel X (Transect)")
    axes[3].set_ylabel("VH (dB)")
    axes[3].set_title("Shoreline Edge Profile")
    axes[3].legend(fontsize=8)

    out = out_dir / "speckle_filter_comparison.png"
    fig.suptitle(
        "India_1050276 Speckle Filter Comparison & Edge Profile", fontsize=12, fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def make_loeo_bolivia_overlay(bolivia: EventSample, out_dir: Path) -> Path:
    """3. LOEO prediction vs reference colored TP/FP/FN."""
    pred, m = evaluate_config_on_sample(
        bolivia, DetectorConfig(method="kittler_illingworth"), speckle_filter="gamma_map"
    )
    rgb = _tp_fp_fn_rgb(pred, bolivia.label_raw)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    axes[0].imshow(bolivia.vh_db, cmap="gray", vmin=-28, vmax=-8)
    axes[0].set_title("Bolivia_129334 VH (dB)")
    axes[1].imshow(np.where(bolivia.label_raw != -1, bolivia.label_raw == 1, 0.5), cmap="cividis")
    axes[1].set_title("Hand-Labeled Reference")
    axes[2].imshow(rgb)
    axes[2].set_title(f"LOEO KI+GammaMAP\nIoU={m['iou']:.3f} | F1={m['f1']:.3f}")
    axes[2].legend(
        handles=[
            Patch(facecolor=C_TP, label="TP"),
            Patch(facecolor=C_FP, label="FP"),
            Patch(facecolor=C_FN, label="FN"),
            Patch(facecolor=C_IGN, label="Ignore"),
        ],
        loc="lower right",
        fontsize=8,
    )
    for ax in axes:
        ax.axis("off")

    out = out_dir / "loeo_bolivia_overlay.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def make_cloud_crossover(m6_summary: dict[str, Any], out_dir: Path) -> Path:
    """4. Optical IoU vs cloud fraction with SAR horizontal line (title includes SIMULATED)."""
    e9 = m6_summary["e9_e13"]
    curve = e9["e9_optical_curve"]
    xs = [r["cloud_pct"] for r in curve]
    opt_y = [r["optical_iou"] for r in curve]
    opt_lo = [r["optical_ci95"][0] for r in curve]
    opt_hi = [r["optical_ci95"][1] for r in curve]
    sar_y = e9["sar_iou_mean"]

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot(xs, opt_y, "o-", color="#0072B2", linewidth=2.0, label="Optical NDWI (Mean IoU)")
    ax.fill_between(xs, opt_lo, opt_hi, color="#0072B2", alpha=0.18, label="Optical 95% CI")
    ax.axhline(
        sar_y, color="#D55E00", linestyle="--", linewidth=2.0, label=f"SAR Otsu+RLee ({sar_y})"
    )
    ax.axvline(e9["optical_crossover_cloud_pct"], color="#555555", linestyle=":", linewidth=1.2)
    ax.set_xlabel("Cloud Cover (%)")
    ax.set_ylabel("Flood IoU")
    ax.set_title("SIMULATED Optical NDWI vs. Sentinel-1 SAR Under Cloud Cover")
    ax.legend(fontsize=8.5)

    out = out_dir / "cloud_crossover.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def make_reliability_and_coverage(
    samples: list[EventSample], m6_summary: dict[str, Any], out_dir: Path
) -> Path:
    """5. Reliability diagram + conformal coverage bars (in-dist vs held-out Bolivia)."""
    unet_res = train_and_eval_unet_loeo(samples, held_out_event="Bolivia_demo", epochs=12, seed=42)
    cal_s = next(s for s in samples if s.event != "Bolivia_demo")
    test_s = next(s for s in samples if s.event == "Bolivia_demo")
    cal_probs = predict_unet_mc(unet_res["model"], cal_s, mc_passes=6).mean(axis=0)
    rel_in = compute_ece_and_reliability(cal_probs, cal_s.label_raw)
    rel_ood = compute_ece_and_reliability(unet_res["mean_prob"], test_s.label_raw)

    e11 = m6_summary["e11"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect")
    for label, rel, col in [
        ("In-Dist (India)", rel_in, "#0072B2"),
        ("Held-Out (Bolivia)", rel_ood, "#D55E00"),
    ]:
        bins = rel.get("bins", [])
        if bins:
            axes[0].plot(
                [b["mean_conf"] for b in bins],
                [b["empirical_freq"] for b in bins],
                "o-",
                color=col,
                label=f"{label} (ECE={rel['ece']:.3f})",
            )
    axes[0].set_xlabel("Predicted Probability")
    axes[0].set_ylabel("Empirical Flood Frequency")
    axes[0].set_title("U-Net Reliability Diagram (MC-Dropout)")
    axes[0].legend(fontsize=8.5)

    bars = [e11["conformal_in_cov"], e11["conformal_ood_cov"]]
    axes[1].bar(["In-Dist\n(India)", "Held-Out OOD\n(Bolivia)"], bars, color=["#009E73", "#D55E00"])
    axes[1].axhline(0.90, color="#333333", linestyle="--", label="Target Coverage (0.90)")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_ylabel("Empirical Pixel Coverage")
    axes[1].set_title("Split-Conformal Coverage (alpha=0.10)")
    for i, v in enumerate(bars):
        axes[1].text(i, v + 0.03, f"{v:.3f}", ha="center", fontweight="bold")
    axes[1].legend(fontsize=8.5)

    out = out_dir / "reliability_and_coverage.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def make_ensemble_agreement_map(bolivia: EventSample, out_dir: Path) -> Path:
    """6. Per-pixel 4-detector agreement map for Bolivia_demo."""
    ens = ensemble_detector_agreement(bolivia.vv_db, bolivia.vh_db, bolivia.label_raw)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(ens["agreement_map"], cmap="cividis", vmin=0.0, vmax=1.0)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Detector Consensus Fraction (0–1)")
    ax.set_title(
        f"Bolivia_demo 4-Detector Agreement\n"
        f"Acc(unanimous)={ens['accuracy_when_unanimous']:.3f} vs "
        f"Acc(split)={ens['accuracy_when_split']:.3f}"
    )
    ax.axis("off")

    out = out_dir / "ensemble_agreement_map.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def make_error_atlas(samples: list[EventSample], out_dir: Path) -> Path:
    """7. Top-6 highest-error (event, method) pairs from m5_results.parquet."""
    df = pd.read_parquet("docs/results/m5_results.parquet")
    worst = df.sort_values("iou", ascending=True).head(6)
    by_event = {s.event: s for s in samples}

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.6))
    ax_list = axes.ravel()

    for idx, (_, row) in enumerate(worst.iterrows()):
        s = by_event[str(row["event"])]
        pred, _ = evaluate_config_on_sample(
            s,
            DetectorConfig(method=row["method"]),  # type: ignore[arg-type]
            speckle_filter=str(row["speckle_filter"]),
            window_size=int(row["window_size"]),
        )
        rgb = _tp_fp_fn_rgb(pred, s.label_raw)
        ax_list[idx].imshow(rgb)
        ax_list[idx].set_title(
            f"{row['event']} | {row['method']}\n"
            f"IoU={row['iou']:.3f}, F1={row['f1']:.3f}\n"
            f"[DEM not cached: slope/HAND N/A]",
            fontsize=8.5,
        )
        ax_list[idx].axis("off")

    fig.legend(
        handles=[
            Patch(facecolor=C_TP, label="TP"),
            Patch(facecolor=C_FP, label="FP"),
            Patch(facecolor=C_FN, label="FN"),
            Patch(facecolor=C_IGN, label="Ignore (-1)"),
        ],
        loc="lower center",
        ncol=4,
        fontsize=9,
    )
    out = out_dir / "error_atlas.png"
    fig.suptitle("Top-6 Highest-Error Chips from M5 Results", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.96))
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    _set_style()
    out_dir = Path("docs/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = load_demo_event_samples(seed=42)
    by_event = {s.event: s for s in samples}
    m6_summary = json.loads(Path("docs/results/m6_summary.json").read_text(encoding="utf-8"))

    generated = [
        make_hero_flood_panel(by_event["Bolivia_demo"], out_dir),
        make_speckle_filter_comparison(by_event["India_demo"], out_dir),
        make_loeo_bolivia_overlay(by_event["Bolivia_demo"], out_dir),
        make_cloud_crossover(m6_summary, out_dir),
        make_reliability_and_coverage(samples, m6_summary, out_dir),
        make_ensemble_agreement_map(by_event["Bolivia_demo"], out_dir),
        make_error_atlas(samples, out_dir),
    ]
    for p in generated:
        print(f"Generated {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
