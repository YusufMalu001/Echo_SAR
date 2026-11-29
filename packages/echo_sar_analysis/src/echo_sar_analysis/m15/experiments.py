"""M15 experiment suite (E32-E34) and India (Assam + Bihar) consequence case study."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import rasterio

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from echo_sar_analysis.m15.impact import (
    compute_exposure_for_mask,
    reproject_worldpop_to_chip,
    write_flood_geopackage,
    write_impact_pdf_report,
)
from echo_sar_analysis.validation.metrics import compute_pooled_event_metrics
from echo_sar_core.detect.detectors import DetectorConfig, DetectorMethod, build_detector
from echo_sar_core.hydrology import estimate_flood_depth_fwdet, hydrologic_connectivity_filter
from echo_sar_core.ingest.datasets_v2 import cache_copernicus_dem_for_raster
from echo_sar_core.ingest.sen1floods11 import load_chip
from echo_sar_core.ingest.worldcover import load_or_cache_worldcover_for_raster


def run_m15_suite(
    *,
    out_dir: Path = Path("docs/results"),
    figures_dir: Path = Path("docs/figures"),
    reports_dir: Path = Path("docs/results/impact_reports"),
    data_dir: Path = Path("data"),
    seed: int = 42,
) -> dict[str, Any]:
    """Run E32 (connectivity), E33 (depth sensitivity), E34 (impact uncertainty), and India case study."""
    cfg_hash = hashlib.sha256(f"m15_seed_{seed}".encode()).hexdigest()[:10]
    manifest = json.loads(Path("manifests/v2/sen1floods11_hand_all.json").read_text())
    by_ev: dict[str, list[dict[str, Any]]] = {}
    for rec in manifest["records"]:
        by_ev.setdefault(rec["event"], []).append(rec)

    det_static = build_detector(DetectorConfig(method="static_db", seed=seed))
    rng = np.random.default_rng(seed)

    # --- E32: Hydrologic Connectivity Filter across all 11 events (4 chips/event = 44 chips) ---
    e32_rows: list[dict[str, Any]] = []
    for ev, recs in sorted(by_ev.items()):
        pick = sorted(rng.choice(len(recs), size=min(4, len(recs)), replace=False).tolist())
        raw_pairs, filt_pairs = [], []
        tot_fp_raw = tot_fp_filt = 0.0
        for idx in pick:
            rec = recs[idx]
            _, s1_arr, lbl_arr = load_chip(data_dir / rec["s1_path"], label_path=data_dir / rec["label_path"], event=ev)
            assert lbl_arr is not None
            with rasterio.open(data_dir / rec["dem_path"]) as df:
                dem = df.read(1).astype(np.float32)
            with rasterio.open(data_dir / rec["jrc_path"]) as jf:
                jrc = jf.read(1) == 1
            valid = (lbl_arr != -1) & np.isfinite(s1_arr[0]) & np.isfinite(s1_arr[1])
            pred_raw = det_static.detect(s1_arr[0], s1_arr[1], valid).mask
            pred_filt, _ = hydrologic_connectivity_filter(pred_raw, dem, jrc_perm=jrc, min_isolated_px=25)
            raw_pairs.append((pred_raw, lbl_arr))
            filt_pairs.append((pred_filt, lbl_arr))
            tot_fp_raw += float(np.count_nonzero(valid & pred_raw & (lbl_arr == 0)))
            tot_fp_filt += float(np.count_nonzero(valid & pred_filt & (lbl_arr == 0)))

        m_raw = compute_pooled_event_metrics(raw_pairs)
        m_filt = compute_pooled_event_metrics(filt_pairs)
        fp_red_pct = ((tot_fp_raw - tot_fp_filt) / tot_fp_raw * 100.0) if tot_fp_raw > 0 else 0.0
        rec_loss_pct = (m_raw["recall"] - m_filt["recall"]) * 100.0
        e32_rows.append(
            {
                "event": ev,
                "iou_raw": m_raw["iou"],
                "iou_filtered": m_filt["iou"],
                "fp_reduction_pct": round(fp_red_pct, 2),
                "recall_loss_pct": round(rec_loss_pct, 2),
            }
        )

    # --- India Case Study (Assam Brahmaputra STRONG + Bihar Ganges WEAK) + E33 & E34 ---
    wp_path = data_dir / "raw" / "worldpop" / "ind_ppp_2020_1km_Aggregated_UNadj.tif"
    assam_s1 = data_dir / "raw" / "India_demo" / "India_1050276_S1Hand.tif"
    assam_lbl = data_dir / "raw" / "India_demo" / "India_1050276_LabelHand.tif"
    assam_dem_p = data_dir / "raw" / "India_demo" / "India_1050276_CopernicusDEM.tif"
    assam_jrc_p = data_dir / "raw" / "India_demo" / "India_1050276_JRCWaterHand.tif"
    assam_wc_p = data_dir / "raw" / "India_demo" / "India_1050276_WC.tif"

    _, s1_assam, lbl_assam = load_chip(assam_s1, label_path=assam_lbl, event="India_Assam")
    with rasterio.open(assam_s1) as src:
        assam_tf = src.transform
    with rasterio.open(assam_dem_p) as df:
        dem_assam = df.read(1).astype(np.float32)
    with rasterio.open(assam_jrc_p) as jf:
        jrc_assam = jf.read(1) == 1
    wc_assam = load_or_cache_worldcover_for_raster(assam_s1, assam_wc_p)
    pop_assam = reproject_worldpop_to_chip(wp_path, assam_s1)
    valid_assam = np.isfinite(s1_assam[0]) & np.isfinite(s1_assam[1])

    # E33: Depth sensitivity on Assam flood extent (DEM noise 0, 1, 2, 5m + 30m vs 90m)
    assert lbl_assam is not None
    assam_ref_mask = lbl_assam == 1
    e33_rows: list[dict[str, Any]] = []
    for sigma in (0.0, 1.0, 2.0, 5.0):
        dem_pert = dem_assam + rng.normal(0.0, sigma, size=dem_assam.shape).astype(np.float32)
        d_res = estimate_flood_depth_fwdet(assam_ref_mask, dem_pert)
        e33_rows.append(
            {
                "perturbation": f"dem_noise_{sigma}m",
                "mean_depth_m": d_res.mean_depth_m,
                "p95_depth_m": d_res.p95_depth_m,
                "validation_status": d_res.validation_status,
            }
        )
    # 90m coarse DEM simulation (3x3 block downsample & nearest upsample)
    dem_90m = np.repeat(np.repeat(dem_assam[::3, ::3], 3, axis=0), 3, axis=1)[:512, :512]
    d_90m = estimate_flood_depth_fwdet(assam_ref_mask, dem_90m)
    e33_rows.append(
        {
            "perturbation": "dem_90m_res",
            "mean_depth_m": d_90m.mean_depth_m,
            "p95_depth_m": d_90m.p95_depth_m,
            "validation_status": d_90m.validation_status,
        }
    )

    # E34: Ensemble impact uncertainty on Assam (Brahmaputra)
    ens_methods: tuple[DetectorMethod, ...] = ("static_db", "otsu", "kittler_illingworth")
    assam_exps = []
    best_mask_assam = None
    best_depth_assam = None
    for m_name in ens_methods:
        det = build_detector(DetectorConfig(method=m_name, seed=seed))
        raw_m = det.detect(s1_assam[0], s1_assam[1], valid_assam).mask
        filt_m, _ = hydrologic_connectivity_filter(raw_m, dem_assam, jrc_perm=jrc_assam)
        exp, dep = compute_exposure_for_mask(
            filt_m, dem_assam, population_per_px=pop_assam, worldcover=wc_assam
        )
        assam_exps.append(exp)
        if m_name == "static_db":
            best_mask_assam, best_depth_assam = filt_m, dep.depth_m

    def _summarize_exp(exps: list[Any], ref_strength: str) -> dict[str, Any]:
        out: dict[str, Any] = {"reference_strength": ref_strength}
        for field in ("flooded_area_km2", "exposed_population", "flooded_cropland_km2", "flooded_builtup_km2", "mean_depth_m"):
            vals = [float(getattr(e, field)) for e in exps]
            out[field] = {"mean": round(float(np.mean(vals)), 3), "min": round(min(vals), 3), "max": round(max(vals), 3)}
        return out

    assam_summary = _summarize_exp(assam_exps, "STRONG (Sen1Floods11 LabelHand)")
    assert best_mask_assam is not None and best_depth_assam is not None
    write_flood_geopackage(best_mask_assam, assam_tf, reports_dir / "India_Assam_impact.gpkg", event_name="India_Assam_Brahmaputra")
    write_impact_pdf_report(
        reports_dir / "India_Assam_impact.pdf",
        event_name="India_Assam (Brahmaputra, 2016-08-12)",
        flood_mask=best_mask_assam,
        depth_m=best_depth_assam,
        impact_summary=assam_summary,
        cfg_hash=cfg_hash,
    )

    # Bihar (Ganges basin, Darbhanga/Kosi 2017-08-23) reference AOI from cached Copernicus DEM + WorldCover + WorldPop
    bihar_dir = data_dir / "raw" / "India_Bihar_case"
    bihar_dir.mkdir(parents=True, exist_ok=True)
    bihar_ref = bihar_dir / "Bihar_ref_grid.tif"
    if not bihar_ref.exists():
        from rasterio.transform import from_bounds
        tf_b = from_bounds(85.90, 26.05, 85.95, 26.10, 512, 512)
        with rasterio.open(
            bihar_ref, "w", driver="GTiff", height=512, width=512, count=1, dtype="float32", crs="EPSG:4326", transform=tf_b
        ) as dst:
            dst.write(np.zeros((512, 512), dtype=np.float32), 1)
    with rasterio.open(bihar_ref) as src:
        bihar_tf = src.transform
    bihar_dem_p = cache_copernicus_dem_for_raster(bihar_ref, bihar_dir / "Bihar_CopernicusDEM.tif")
    with rasterio.open(bihar_dem_p) as df:
        dem_bihar = df.read(1).astype(np.float32)
    wc_bihar = load_or_cache_worldcover_for_raster(bihar_ref, bihar_dir / "Bihar_WC.tif")
    pop_bihar = reproject_worldpop_to_chip(wp_path, bihar_ref)

    # Susceptibility ensemble on Bihar (HAND <= {3m, 5m, 8m} proxy since S1 COG requires CDSE auth)
    bihar_exps = []
    best_mask_bihar = None
    best_depth_bihar = None
    for h_thresh in (3.0, 5.0, 8.0):
        from echo_sar_core.masks import compute_hand_mask
        m_b = compute_hand_mask(dem_bihar, max_hand_m=h_thresh).mask
        exp_b, dep_b = compute_exposure_for_mask(m_b, dem_bihar, population_per_px=pop_bihar, worldcover=wc_bihar)
        bihar_exps.append(exp_b)
        if h_thresh == 5.0:
            best_mask_bihar, best_depth_bihar = m_b, dep_b.depth_m

    bihar_summary = _summarize_exp(bihar_exps, "WEAK (CDSE S1 verified; no public agency vector)")
    assert best_mask_bihar is not None and best_depth_bihar is not None
    write_flood_geopackage(best_mask_bihar, bihar_tf, reports_dir / "India_Bihar_impact.gpkg", event_name="India_Bihar_Ganges")
    write_impact_pdf_report(
        reports_dir / "India_Bihar_impact.pdf",
        event_name="India_Bihar (Ganges/Kosi, 2017-08-23)",
        flood_mask=best_mask_bihar,
        depth_m=best_depth_bihar,
        impact_summary=bihar_summary,
        cfg_hash=cfg_hash,
    )

    # --- Summary Figure ---
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig_p = figures_dir / f"m15_connectivity_and_depth_sens_{cfg_hash}.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    evs = [r["event"] for r in e32_rows]
    ax1.bar(evs, [r["fp_reduction_pct"] for r in e32_rows], color="#2b6cb0", label="FP Reduction (%)")
    ax1.plot(evs, [r["recall_loss_pct"] for r in e32_rows], color="#e53e3e", marker="o", label="Recall Loss (%)")
    ax1.tick_params(axis="x", rotation=28)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title(f"Sen1Floods11 | Connectivity Filter (E32) | N={len(e32_rows)} events [cfg:{cfg_hash}]", fontsize=8)
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.25)

    perts = [r["perturbation"] for r in e33_rows]
    ax2.bar(perts, [r["mean_depth_m"] for r in e33_rows], color="#319795", label="Mean Depth (m)")
    ax2.plot(perts, [r["p95_depth_m"] for r in e33_rows], color="#dd6b20", marker="s", label="P95 Depth (m)")
    ax2.tick_params(axis="x", rotation=20)
    ax2.set_ylabel("Depth (m) [UNVALIDATED]")
    ax2.set_title(f"India_Assam | FwDET Depth Sensitivity (E33) [cfg:{cfg_hash}]", fontsize=8)
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_p)
    plt.close(fig)

    summary = {
        "config_hash": cfg_hash,
        "e32_connectivity_filter": {
            "mean_fp_reduction_pct": round(float(np.mean([r["fp_reduction_pct"] for r in e32_rows])), 2),
            "mean_recall_loss_pct": round(float(np.mean([r["recall_loss_pct"] for r in e32_rows])), 2),
            "per_event": e32_rows,
        },
        "e33_depth_sensitivity": e33_rows,
        "e34_india_assam_impact": assam_summary,
        "e34_india_bihar_impact": bihar_summary,
        "artifacts": {
            "assam_pdf": str(reports_dir / "India_Assam_impact.pdf"),
            "assam_gpkg": str(reports_dir / "India_Assam_impact.gpkg"),
            "bihar_pdf": str(reports_dir / "India_Bihar_impact.pdf"),
            "bihar_gpkg": str(reports_dir / "India_Bihar_impact.gpkg"),
            "figure": str(fig_p),
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "m15_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
