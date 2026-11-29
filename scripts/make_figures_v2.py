"""Regenerate all M19 v2.0.0 figures into docs/figures/ with shared style & size guarantees."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_style import PALETTE, apply_v2_style, optimize_png, save_figure

from echo_sar_core.detect.detectors import DetectorConfig, build_detector
from echo_sar_core.hydrology import estimate_flood_depth_fwdet, hydrologic_connectivity_filter
from echo_sar_core.ingest.sen1floods11 import load_chip


def main() -> None:
    apply_v2_style()
    fig_dir = Path("docs/figures")
    res_dir = Path("docs/results")
    fig_dir.mkdir(parents=True, exist_ok=True)

    m10 = json.loads((res_dir / "v2_m10_summary.json").read_text())
    m11 = json.loads((res_dir / "m11_summary.json").read_text())
    m14 = json.loads((res_dir / "m14_summary.json").read_text())
    m15 = json.loads((res_dir / "m15_summary.json").read_text())
    m16 = json.loads((res_dir / "m16_summary.json").read_text())
    m17 = json.loads((res_dir / "m17_summary.json").read_text())
    df_ev = pd.read_parquet(res_dir / "v2_events.parquet")
    df_ch = pd.read_parquet(res_dir / "v2_chips.parquet")

    # 00: Graphical Abstract (India_1050276 real SAR -> Score -> Mask+Depth -> Impact)
    _, s1_ind, lbl_ind = load_chip(
        Path("data/raw/India_demo/India_1050276_S1Hand.tif"),
        label_path=Path("data/raw/India_demo/India_1050276_LabelHand.tif"),
    )
    with rasterio.open("data/raw/India_demo/India_1050276_CopernicusDEM.tif") as df:
        dem_ind = df.read(1).astype(np.float32)
    with rasterio.open("data/raw/India_demo/India_1050276_JRCWaterHand.tif") as jf:
        jrc_ind = jf.read(1) == 1
    valid_ind = np.isfinite(s1_ind[0]) & np.isfinite(s1_ind[1])
    out_ind = build_detector(DetectorConfig(method="static_db", seed=42)).detect(s1_ind[0], s1_ind[1], valid_ind)
    filt_ind, _ = hydrologic_connectivity_filter(out_ind.mask, dem_ind, jrc_perm=jrc_ind)
    dep_ind = estimate_flood_depth_fwdet(filt_ind, dem_ind)

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    axes[0].imshow(s1_ind[1], cmap="gray", vmin=-30, vmax=-5)
    axes[0].set_title("1. Sentinel-1 VH (dB)")
    axes[1].imshow(out_ind.confidence, cmap="viridis", vmin=0, vmax=1)
    axes[1].set_title("2. Change Confidence")
    axes[2].imshow(np.where(filt_ind, dep_ind.depth_m, np.nan), cmap="Blues", vmin=0, vmax=2.5)
    axes[2].set_title("3. Extent + FwDET Depth [UNVAL]")
    axes[3].axis("off")
    assam = m15["e34_india_assam_impact"]
    axes[3].text(
        0.05, 0.55,
        f"4. India_Assam Impact\n(STRONG ref)\n\n"
        f"Area: {assam['flooded_area_km2']['mean']:.2f} km²\n"
        f"[{assam['flooded_area_km2']['min']:.2f}, {assam['flooded_area_km2']['max']:.2f}]\n\n"
        f"Pop: {assam['exposed_population']['mean']:.0f}\n"
        f"[{assam['exposed_population']['min']:.0f}, {assam['exposed_population']['max']:.0f}]\n\n"
        f"Crop: {assam['flooded_cropland_km2']['mean']:.2f} km²",
        fontsize=11, va="center", bbox=dict(boxstyle="round", facecolor="#EDF2F7", edgecolor=PALETTE["blue"]),
    )
    for ax in axes[:3]:
        ax.axis("off")
    fig.suptitle(f"Sen1Floods11 | India_Assam (India_1050276) | static_db + Hydrology | N=1 event [cfg:{m15['config_hash']}]")
    fig.tight_layout()
    save_figure(fig, fig_dir / "00_graphical_abstract.png", save_svg=False)

    # 01: Speckle Filtering & Boundary Fidelity (from v2_events.parquet)
    sp_tags = ["otsu+none", "otsu+refined_lee", "otsu+gamma_map", "kittler_illingworth+gamma_map", "static_db+none"]
    sp_rows = [r for r in m10["event_summary"] if r["method_tag"] in sp_tags]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    lbls = [r["method_tag"].replace("+", "\n+") for r in sp_rows]
    ious = [r["event_iou_mean"] for r in sp_rows]
    lo = [r["event_iou_mean"] - r["event_iou_ci"][0] for r in sp_rows]
    hi = [r["event_iou_ci"][1] - r["event_iou_mean"] for r in sp_rows]
    bf1s = [r["boundary_f1_2px"] for r in sp_rows]
    ax1.bar(lbls, ious, yerr=[lo, hi], capsize=4, color=PALETTE["blue"], alpha=0.9)
    ax1.axhline(m10["label_noise_ceiling"]["mean_jitter_1px_iou"], color=PALETTE["vermillion"], linestyle="--", label="±1px Ceiling (0.819)")
    ax1.set_ylabel("Event-Pooled IoU (95% CI)")
    ax1.set_ylim(0, 0.95)
    ax1.legend(loc="upper left")
    ax1.set_title("IoU vs. Label-Noise Ceiling")
    ax2.bar(lbls, bf1s, color=PALETTE["green"], alpha=0.9)
    ax2.set_ylabel("Boundary F1 (2 px)")
    ax2.set_ylim(0, 0.6)
    ax2.set_title("Boundary Fidelity (2 px)")
    fig.suptitle(f"Sen1Floods11 | HandLabeled All-Events | Speckle & Thresholds | N=11 events [cfg:{m10['config_hash']}]")
    fig.tight_layout()
    save_figure(fig, fig_dir / "01_speckle_filter_v2.png", save_svg=True)

    # 02: Cross-Event Generalization (per-event bars + forest plot of delta IoU vs static_db)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    ev_s = df_ev[df_ev["method_tag"] == "static_db+none"].sort_values("event")
    ev_k = df_ev[df_ev["method_tag"] == "kittler_illingworth+gamma_map"].sort_values("event")
    x = np.arange(len(ev_s))
    ax1.bar(x - 0.18, ev_s["iou"], width=0.35, color=PALETTE["blue"], label="static_db+none")
    ax1.bar(x + 0.18, ev_k["iou"], width=0.35, color=PALETTE["orange"], label="kittler_illingworth+gamma_map")
    ax1.axhline(m10["label_noise_ceiling"]["mean_jitter_1px_iou"], color=PALETTE["vermillion"], linestyle="--", label="±1px Ceiling")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ev_s["event"], rotation=30, ha="right")
    ax1.set_ylabel("Pooled Event IoU")
    ax1.set_ylim(0, 1.0)
    ax1.legend(loc="upper right", fontsize=9)
    ax1.set_title("Per-Event IoU (11 Events)")

    lmm = m10["lmm_comparisons"]
    m_names = [r["method"] for r in lmm]
    deltas = [r["delta_estimate"] for r in lmm]
    ci95 = [1.96 * r["se"] for r in lmm]
    y_pos = np.arange(len(m_names))
    ax2.errorbar(deltas, y_pos, xerr=ci95, fmt="o", color=PALETTE["vermillion"], capsize=4)
    ax2.axvline(0.0, color="black", linestyle="--")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(m_names)
    ax2.set_xlabel("LMM ΔIoU vs. static_db+none (95% CI)")
    ax2.set_title("Paired Event-Level Forest Plot")
    fig.suptitle(f"Sen1Floods11 | HandLabeled LOEO | Cross-Event Generalization | N=11 events (446 chips) [cfg:{m10['config_hash']}]")
    fig.tight_layout()
    save_figure(fig, fig_dir / "02_cross_event_iou_forest.png", save_svg=True)

    # 03: Beyond Open Water (E15 Missed-Area + E16 GBDT Ablation)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.5))
    e15 = m11["e15_missed_area"]
    cls_keys = ["open_flood_water", "flooded_vegetation", "flooded_urban"]
    missed = [e15[k]["mean_missed_fraction"] * 100.0 for k in cls_keys]
    detected = [100.0 - m for m in missed]
    ax1.bar(cls_keys, detected, color=PALETTE["blue"], label="Detected by static_db (%)")
    ax1.bar(cls_keys, missed, bottom=detected, color=PALETTE["vermillion"], label="Missed by static_db (%)")
    ax1.axhline(80.0, color="black", linestyle=":", label="20% Missed Threshold")
    ax1.set_ylabel("Share of Reference Flood Area (%)")
    ax1.set_title("E15: Missed Flooded Area by Class")
    ax1.legend(loc="lower left", fontsize=9)

    e16 = m11["e16_ablation"]
    abl_names = list(e16.keys())
    abl_ious = [e16[k]["open_flood_water"]["iou"] for k in abl_names]
    ax2.barh(abl_names, abl_ious, color=PALETTE["green"])
    ax2.set_xlabel("UrbanSARFloods LOEO Open-Flood IoU")
    ax2.set_title("E16: GBDT Physics Feature Ablation")
    fig.suptitle(f"Sen1Floods11 + UrbanSARFloods | M11 Beyond Open Water | N=49 chips [cfg:{m11['config_hash']}]")
    fig.tight_layout()
    save_figure(fig, fig_dir / "03_beyond_open_water.png", save_svg=True)

    # 04: Uncertainty Under Shift (E28 Coverage vs Event + E31 AL Budget)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    s11_cov = [r for r in m14["e28_per_event_and_ood"] if r["dataset"] == "sen1floods11"]
    evs_c = [r["event"] for r in s11_cov]
    ax1.plot(evs_c, [r["split_cov"] for r in s11_cov], marker="o", color=PALETTE["vermillion"], label="Split CP")
    ax1.plot(evs_c, [r["weighted_cov"] for r in s11_cov], marker="s", color=PALETTE["purple"], label="Weighted CP")
    ax1.plot(evs_c, [r["kshot_cov"] for r in s11_cov], marker="^", color=PALETTE["green"], label="K=2 Recalibration")
    ax1.axhline(0.90, color="black", linestyle="--", label="Target 0.90")
    ax1.tick_params(axis="x", rotation=28)
    ax1.set_ylabel("Empirical Coverage")
    ax1.set_ylim(0.65, 1.02)
    ax1.set_title("E28: Conformal Coverage Under Shift")
    ax1.legend(fontsize=8)

    e31 = m14["e31_active_learning"]
    bs = [1, 5, 10, 20]
    ax2.plot(bs, [e31[str(b)]["uncertainty_iou"] for b in bs], marker="o", color=PALETTE["blue"], label="Uncertainty Sampling")
    ax2.plot(bs, [e31[str(b)]["random_iou"] for b in bs], marker="s", color=PALETTE["orange"], label="Random Sampling")
    ax2.set_xlabel("Labeled Chips Budget (K)")
    ax2.set_ylabel("Target-Event IoU")
    ax2.set_title("E31: Active Learning Budget Curve")
    ax2.legend(fontsize=9)
    fig.suptitle(f"Sen1Floods11 | LOEO All-Events | Uncertainty Under Shift | N=11 events [cfg:{m14['config_hash']}]")
    fig.tight_layout()
    save_figure(fig, fig_dir / "04_uncertainty_under_shift.png", save_svg=True)

    # 05: Hydrology, Depth, & India Impact (E32 + E34)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    e32 = m15["e32_connectivity_filter"]["per_event"]
    ax1.bar([r["event"] for r in e32], [r["fp_reduction_pct"] for r in e32], color=PALETTE["blue"], label="FP Reduction (%)")
    ax1.plot([r["event"] for r in e32], [r["recall_loss_pct"] for r in e32], color=PALETTE["vermillion"], marker="o", label="Recall Loss (%)")
    ax1.tick_params(axis="x", rotation=28)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("E32: Connectivity Filter (11 Events)")
    ax1.legend(fontsize=9)

    assam = m15["e34_india_assam_impact"]
    bihar = m15["e34_india_bihar_impact"]
    cats = ["Flood Area (km²)", "Exposed Pop (x1k)", "Cropland (km²)"]
    a_m = [assam["flooded_area_km2"]["mean"], assam["exposed_population"]["mean"] / 1000.0, assam["flooded_cropland_km2"]["mean"]]
    b_m = [bihar["flooded_area_km2"]["mean"], bihar["exposed_population"]["mean"] / 1000.0, bihar["flooded_cropland_km2"]["mean"]]
    x2 = np.arange(len(cats))
    ax2.bar(x2 - 0.18, a_m, width=0.35, color=PALETTE["green"], label="Assam (STRONG ref)")
    ax2.bar(x2 + 0.18, b_m, width=0.35, color=PALETTE["orange"], label="Bihar (WEAK ref)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("Impact Magnitude")
    ax2.set_title("E34: India Consequence Case Study")
    ax2.legend(fontsize=9)
    fig.suptitle(f"Sen1Floods11 + India Case Study | Hydrology & Exposure | N=11+2 events [cfg:{m15['config_hash']}]")
    fig.tight_layout()
    save_figure(fig, fig_dir / "05_hydrology_india_impact.png", save_svg=True)

    # 06: Operations Latency & Pareto (E35 + E36)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.5))
    rep_evs = m16["e35_e37_replay"]["events"]
    ev_ids = [r["event_id"] for r in rep_evs]
    load_det = [(r["stage_ms"]["data_load"] + r["stage_ms"]["detect"]) / 1000.0 for r in rep_evs]
    hydro_s = [r["stage_ms"]["hydrology_post"] / 1000.0 for r in rep_evs]
    ax1.bar(ev_ids, load_det, color=PALETTE["blue"], label="Load + Fast Detect (s)")
    ax1.bar(ev_ids, hydro_s, bottom=load_det, color=PALETTE["sky"], label="Hydrology Postprocess (s)")
    ax1.set_ylabel("Processing Time (s / chip)")
    ax1.set_title("E35: Fast-Path Latency Breakdown")
    ax1.legend(fontsize=9)

    for r in m16["e36_accuracy_latency"]:
        ax2.scatter(r["mean_latency_ms"], r["pooled_iou"], s=100, color=PALETTE["blue"])
        ax2.annotate(r["method"], (r["mean_latency_ms"], r["pooled_iou"]), xytext=(6, 4), textcoords="offset points", fontsize=10)
    ax2.set_xscale("log")
    ax2.set_xlabel("Mean Per-Chip Latency (ms, log)")
    ax2.set_ylabel("Pooled IoU")
    ax2.set_title("E36: Accuracy-Latency Pareto (N=30)")
    fig.suptitle(f"Sen1Floods11 | Operational Service Replay | N=3 replay / 30 Pareto [cfg:{m16['config_hash']}]")
    fig.tight_layout()
    save_figure(fig, fig_dir / "06_operations_pareto.png", save_svg=True)

    # 07: Robustness & Failure Taxonomy (E38 + E40)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    df38 = pd.DataFrame(m17["e38_records"])
    for m_name, grp in df38.groupby("method"):
        sm = grp.groupby("severity")["pooled_iou"].mean()
        ax1.plot(sm.index, sm.values, marker="o", label=m_name)
    ax1.set_xlabel("ECHO-C Corruption Severity (1-5)")
    ax1.set_ylabel("Mean Pooled IoU")
    ax1.set_title("E38: ECHO-C Robustness Curves (N=22)")
    ax1.legend(fontsize=8, ncol=2)

    tax = m17["e40_failure_taxonomy_top200"]
    ax2.barh(list(tax.keys()), list(tax.values()), color=PALETTE["purple"])
    ax2.set_xlabel("Chip Count (Total = 200)")
    ax2.set_title("E40: Top-200 Failure Taxonomy")
    fig.suptitle(f"Sen1Floods11 | ECHO-C & Failure Taxonomy | N=200 error chips [cfg:{m17['config_hash']}]")
    fig.tight_layout()
    save_figure(fig, fig_dir / "07_robustness_explain_failure.png", save_svg=True)

    # 08: Pakistan_demo Diagnostic Figure
    _, s1_pk, lbl_pk = load_chip(
        Path("data/raw/Pakistan_demo/Pakistan_43105_S1Hand.tif"),
        label_path=Path("data/raw/Pakistan_demo/Pakistan_43105_LabelHand.tif"),
    )
    assert lbl_pk is not None
    v_pk = (lbl_pk != -1) & np.isfinite(s1_pk[0]) & np.isfinite(s1_pk[1])
    pred_otsu_pk = build_detector(DetectorConfig(method="otsu", seed=42)).detect(s1_pk[0], s1_pk[1], v_pk).mask
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    axes[0].imshow(s1_pk[1], cmap="gray", vmin=-30, vmax=-5)
    axes[0].set_title("S1 VH (Unimodal Dry Land)")
    axes[1].imshow(lbl_pk == 1, cmap="Greens")
    axes[1].set_title("LabelHand (271 px = 0.1036%)")
    axes[2].imshow(pred_otsu_pk, cmap="Reds")
    axes[2].set_title("Otsu Split (54,001 FP = 5.40 km²)")
    for ax in axes:
        ax.axis("off")
    fig.suptitle("Sen1Floods11 | Pakistan_demo (Pakistan_43105) | Near-Empty Collapse Diagnostic | N=1 chip [cfg:m10_v2]")
    fig.tight_layout()
    save_figure(fig, fig_dir / "08_pakistan_diagnostic.png", save_svg=False)

    # Optimize all existing PNGs in docs/figures/ to <=1600px and <500KB
    for p in sorted(fig_dir.glob("*.png")):
        optimize_png(p)

    # Build 20-second Workbench Walkthrough GIF from the 4 real 1440x900 Playwright screenshots
    wb_names = ["workbench_swipe.png", "workbench_compare.png", "workbench_uncertainty.png", "workbench_export.png"]
    wb_frames = [Image.open(fig_dir / n).resize((960, 600), Image.Resampling.LANCZOS).convert("P", palette=Image.Palette.ADAPTIVE) for n in wb_names]
    # 4 frames x 5s = 20s loop
    wb_frames[0].save(
        fig_dir / "workbench_walkthrough.gif",
        save_all=True,
        append_images=wb_frames[1:],
        duration=5000,
        loop=0,
        optimize=True,
    )

    # Build social_preview.png (1280x640) with title, tagline, and real 02_cross_event_iou_forest panel
    sp = Image.new("RGB", (1280, 640), "white")
    draw = ImageDraw.Draw(sp)
    draw.rectangle([0, 0, 1280, 130], fill=(0, 114, 178))
    draw.text((40, 28), "ECHO-SAR v2.0.0 & ECHO-Bench", fill=(255, 255, 255))
    draw.text((40, 76), "Event-Level Sentinel-1 SAR Flood Mapping, Robustness (ECHO-C), & Conformal Uncertainty", fill=(230, 245, 255))
    panel = Image.open(fig_dir / "02_cross_event_iou_forest.png").convert("RGB")
    panel.thumbnail((1220, 480), Image.Resampling.LANCZOS)
    sp.paste(panel, ((1280 - panel.width) // 2, 145))
    sp.save(fig_dir / "social_preview.png", format="PNG", optimize=True)
    optimize_png(fig_dir / "social_preview.png", max_width=1280, max_bytes=500_000)
    print("Generated and optimized all M19 figures.")


if __name__ == "__main__":
    main()
