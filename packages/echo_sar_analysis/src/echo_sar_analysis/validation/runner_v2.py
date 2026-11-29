"""M10 v2 full-scale validation runner: pooled event-level metrics, full LOEO, OOD sets,
mixed-effects & Bayesian stats, spatial block bootstrap, and label-noise ceiling."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import rasterio

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from echo_sar_analysis.validation.ceiling import (
    boundary_tolerance_oracle_sweep,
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
    holm_bonferroni,
    mixed_effects_method_comparison,
    paired_wilcoxon,
    power_analysis_paired_iou,
    spatial_block_bootstrap_ci,
)
from echo_sar_core.detect.detectors import DetectorConfig, DetectorMethod
from echo_sar_core.errors import MissingTerrainLayerError
from echo_sar_core.ingest.sen1floods11 import load_chip
from echo_sar_core.speckle import linear_to_db

METHODS_V2: tuple[tuple[DetectorMethod, str, int, bool], ...] = (
    ("static_db", "none", 5, False),
    ("otsu", "none", 3, False),
    ("otsu", "refined_lee", 5, False),
    ("otsu", "gamma_map", 5, False),
    ("kittler_illingworth", "gamma_map", 5, False),
    ("hsba", "refined_lee", 5, False),
    ("hsba", "refined_lee", 5, True),  # With real Copernicus DEM + HAND + JRC mask
)


def load_sen1floods11_hand_samples(
    manifest_path: Path = Path("manifests/v2/sen1floods11_hand_all.json"),
    data_dir: Path = Path("data"),
) -> list[EventSample]:
    """Load all Sen1Floods11 hand-labeled chips with required DEM & JRC layers."""
    payload = json.loads(manifest_path.read_text())
    samples: list[EventSample] = []
    for rec in payload["records"]:
        s1_path = data_dir / rec["s1_path"]
        lbl_path = data_dir / rec["label_path"]
        jrc_rel = rec.get("jrc_path")
        dem_rel = rec.get("dem_path")
        if not jrc_rel or not dem_rel:
            raise MissingTerrainLayerError(
                f"Manifest entry {rec['chip_id']} missing jrc_path or dem_path",
                "Run ingest_sen1floods11_hand_all(cache_dem=True).",
            )
        jrc_path = data_dir / jrc_rel
        dem_path = data_dir / dem_rel
        if not jrc_path.exists() or not dem_path.exists():
            raise MissingTerrainLayerError(
                f"Missing cached terrain file for {rec['chip_id']}: {dem_path} / {jrc_path}",
                "Run ingest_sen1floods11_hand_all(cache_dem=True).",
            )
        _, s1_arr, lbl_arr = load_chip(s1_path, label_path=lbl_path, event=rec["event"])
        assert lbl_arr is not None
        with rasterio.open(jrc_path) as jf:
            jrc = jf.read(1).astype(np.int64)
        with rasterio.open(dem_path) as df:
            dem = df.read(1).astype(np.float32)

        samples.append(
            EventSample(
                event=rec["event"],
                chip_id=rec["chip_id"],
                vv_db=s1_arr[0],
                vh_db=s1_arr[1],
                label_raw=lbl_arr.astype(np.int64),
                dem=dem,
                jrc_water=jrc,
            )
        )
    return samples


def load_kuro_siwo_ood_samples(
    manifest_path: Path = Path("manifests/v2/kuro_siwo_ood.json"),
    data_dir: Path = Path("data"),
) -> list[EventSample]:
    """Load Kuro Siwo OOD subset (mapping class 2=Flood -> 1, 0/1 -> 0, invalid -> -1)."""
    payload = json.loads(manifest_path.read_text())
    samples: list[EventSample] = []
    for rec in payload["records"]:
        z = np.load(data_dir / rec["npz_path"])
        vv_db = linear_to_db(np.maximum(z["vv_lin"], 1e-6))
        vh_db = linear_to_db(np.maximum(z["vh_lin"], 1e-6))
        pre_vv_db = linear_to_db(np.maximum(z["pre_vv_lin"], 1e-6))
        pre_vh_db = linear_to_db(np.maximum(z["pre_vh_lin"], 1e-6))
        raw_m = z["mask_raw"]
        valid = z["valid_mask"]
        lbl = np.where(valid, (raw_m == 2).astype(np.int64), -1)
        jrc_perm = np.where(valid, (raw_m == 1).astype(np.int64), 0)
        samples.append(
            EventSample(
                event=rec["event"],
                chip_id=rec["chip_id"],
                vv_db=vv_db,
                vh_db=vh_db,
                label_raw=lbl,
                pre_vv_db=pre_vv_db,
                pre_vh_db=pre_vh_db,
                dem=z["dem"].astype(np.float32),
                jrc_water=jrc_perm,
            )
        )
    return samples


def load_urbansarfloods_ood_samples(
    manifest_path: Path = Path("manifests/v2/urbansarfloods_ood.json"),
    data_dir: Path = Path("data"),
) -> list[EventSample]:
    """Load UrbanSARFloods OOD subset (bands 0-3=coherence, 4-7=pre/post VH,VV dB; gt>0=flood)."""
    payload = json.loads(manifest_path.read_text())
    samples: list[EventSample] = []
    for rec in payload["records"]:
        z = np.load(data_dir / rec["npz_path"])
        sar = z["sar"]
        pre_vh_db = sar[4].astype(np.float32)
        pre_vv_db = sar[5].astype(np.float32)
        vh_db = sar[6].astype(np.float32)
        vv_db = sar[7].astype(np.float32)
        gt = z["gt"]
        lbl = np.where(np.isfinite(gt), (gt > 0).astype(np.int64), -1)
        samples.append(
            EventSample(
                event=rec["event"],
                chip_id=rec["chip_id"],
                vv_db=vv_db,
                vh_db=vh_db,
                pre_vv_db=pre_vv_db,
                pre_vh_db=pre_vh_db,
                label_raw=lbl,
            )
        )
    return samples


def run_m10_v2_evaluation(
    *,
    out_dir: Path = Path("docs/results"),
    figures_dir: Path = Path("docs/figures"),
    seed: int = 42,
) -> dict[str, Any]:
    """Run full M10 v2 evaluation on Sen1Floods11 (446 chips), Kuro Siwo, and UrbanSARFloods."""
    cfg_payload = {"methods": METHODS_V2, "seed": seed, "min_pos_fraction": 0.005}
    cfg_hash = hashlib.sha256(json.dumps(cfg_payload, sort_keys=True).encode()).hexdigest()[:10]

    s11_samples = load_sen1floods11_hand_samples()
    ks_samples = load_kuro_siwo_ood_samples()
    usf_samples = load_urbansarfloods_ood_samples()

    from echo_sar_core.masks import compute_hand_mask, compute_slope_mask

    # Precompute terrain+JRC masks once per chip (failing loudly if missing)
    terrain_masks: dict[str, np.ndarray] = {}
    for s in s11_samples:
        if s.dem is None or s.jrc_water is None:
            raise MissingTerrainLayerError(
                f"Missing required terrain layers (dem/jrc_water) for event '{s.event}'",
                "Cache CopernicusDEM.tif and JRCWaterHand.tif before running evaluation.",
            )
        slope_excl = compute_slope_mask(s.dem, pixel_size_m=10.0, max_slope_deg=15.0).mask
        hand_keep = compute_hand_mask(s.dem, max_hand_m=15.0).mask
        jrc_perm = s.jrc_water == 1
        terrain_masks[s.chip_id or s.event] = hand_keep & (~slope_excl) & (~jrc_perm)

    # 1. Evaluate all methods on Sen1Floods11 hand-labeled (event-pooled + chip v2)
    chip_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    preds_by_method: dict[str, list[tuple[EventSample, np.ndarray]]] = {}

    for method, filt, win, use_terrain in METHODS_V2:
        tag = f"{method}+{filt}" + ("+terrain" if use_terrain else "")
        print(f"[M10 v2] Evaluating {tag} across {len(s11_samples)} chips...", flush=True)
        preds_by_method[tag] = []
        by_event: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        for s in s11_samples:
            cfg = DetectorConfig(method=method, seed=seed)
            t_mask = terrain_masks[s.chip_id or s.event] if use_terrain else None
            pred, _ = evaluate_config_on_sample(
                s,
                cfg,
                speckle_filter=filt,
                window_size=win,
                hand_mask=t_mask,
                require_terrain_layers=use_terrain,
            )
            preds_by_method[tag].append((s, pred))
            by_event.setdefault(s.event, []).append((pred, s.label_raw))
            cm = compute_scene_metrics_v2(pred, s.label_raw, min_pos_fraction=0.005)
            chip_rows.append(
                {
                    "dataset": "sen1floods11_hand",
                    "event": s.event,
                    "chip_id": s.chip_id or s.event,
                    "method_tag": tag,
                    "method": method,
                    "speckle_filter": filt,
                    "terrain_masked": use_terrain,
                    **cm,
                }
            )

        for ev, pairs in sorted(by_event.items()):
            em = compute_pooled_event_metrics(pairs)
            event_rows.append(
                {
                    "dataset": "sen1floods11_hand",
                    "event": ev,
                    "method_tag": tag,
                    "method": method,
                    "speckle_filter": filt,
                    "terrain_masked": use_terrain,
                    **em,
                }
            )

    df_chips = pd.DataFrame(chip_rows)
    df_events = pd.DataFrame(event_rows)

    # 2. Full Multi-Event LOEO across ALL 11 Sen1Floods11 events
    all_events = sorted({s.event for s in s11_samples})
    candidate_tags = [
        f"{m}+{f}" + ("+terrain" if t else "") for m, f, _, t in METHODS_V2
    ]
    loeo_rows: list[dict[str, Any]] = []
    for held_out in all_events:
        train_ev = df_events[(df_events["event"] != held_out)]
        best_tag = (
            train_ev.groupby("method_tag")["iou"].mean().sort_values(ascending=False).index[0]
        )
        held_row = df_events[
            (df_events["event"] == held_out) & (df_events["method_tag"] == best_tag)
        ].iloc[0]
        loeo_rows.append(
            {
                "held_out_event": held_out,
                "selected_pipeline": best_tag,
                "iou": float(held_row["iou"]),
                "f1": float(held_row["f1"]),
                "boundary_f1_2px": float(held_row["boundary_f1_2px"]),
                "false_alarm_area_km2": float(held_row["false_alarm_area_km2"]),
            }
        )
    df_loeo = pd.DataFrame(loeo_rows)

    # 3. External OOD evaluation (Kuro Siwo & UrbanSARFloods) with best LOEO classical pipeline
    top_tag = df_loeo["selected_pipeline"].mode().iloc[0]
    top_cfg_tuple = [
        (m, f, w, t)
        for m, f, w, t in METHODS_V2
        if (f"{m}+{f}" + ("+terrain" if t else "")) == top_tag
    ][0]
    ood_rows: list[dict[str, Any]] = []
    for ds_name, ds_samples in [("kuro_siwo", ks_samples), ("urbansarfloods", usf_samples)]:
        by_ev: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        for s in ds_samples:
            use_t = top_cfg_tuple[3] and (s.dem is not None and s.jrc_water is not None)
            pred, _ = evaluate_config_on_sample(
                s,
                DetectorConfig(method=top_cfg_tuple[0], seed=seed),
                speckle_filter=top_cfg_tuple[1],
                window_size=top_cfg_tuple[2],
                require_terrain_layers=use_t,
            )
            by_ev.setdefault(s.event, []).append((pred, s.label_raw))
        for ev, pairs in sorted(by_ev.items()):
            em = compute_pooled_event_metrics(pairs)
            ood_rows.append({"dataset": ds_name, "event": ev, "method_tag": top_tag, **em})
    df_ood = pd.DataFrame(ood_rows)

    # 4. Statistics v2: Event bootstrap, Mixed-effects, Holm-Wilcoxon, Bayesian signed-rank, Power
    agg_summary: list[dict[str, Any]] = []
    for tag, grp in df_events.groupby("method_tag", sort=False):
        iou_m, iou_ci = event_bootstrap_ci(grp["iou"].to_numpy(), seed=seed)
        f1_m, f1_ci = event_bootstrap_ci(grp["f1"].to_numpy(), seed=seed)
        bf1_2_m, _ = event_bootstrap_ci(grp["boundary_f1_2px"].to_numpy(), seed=seed)
        fa_m, _ = event_bootstrap_ci(grp["false_alarm_area_km2"].to_numpy(), seed=seed)
        agg_summary.append(
            {
                "method_tag": tag,
                "n_events": len(grp),
                "event_iou_mean": round(iou_m, 4),
                "event_iou_ci": [round(iou_ci[0], 4), round(iou_ci[1], 4)],
                "event_f1_mean": round(f1_m, 4),
                "event_f1_ci": [round(f1_ci[0], 4), round(f1_ci[1], 4)],
                "boundary_f1_2px": round(bf1_2_m, 4),
                "false_alarm_km2_mean": round(fa_m, 4),
            }
        )

    lmm_results = mixed_effects_method_comparison(
        df_events,
        metric_col="iou",
        method_col="method_tag",
        event_col="event",
        baseline_method="static_db+none",
    )

    base_ev_iou = (
        df_events[df_events["method_tag"] == "static_db+none"]
        .sort_values("event")["iou"]
        .to_numpy()
    )
    wilcoxon_rows: list[dict[str, Any]] = []
    raw_p: list[float] = []
    for tag in candidate_tags:
        if tag == "static_db+none":
            continue
        cur = df_events[df_events["method_tag"] == tag].sort_values("event")["iou"].to_numpy()
        w_res = paired_wilcoxon(cur, base_ev_iou)
        bsr = bayesian_signed_rank(cur, base_ev_iou, rope=0.01, seed=seed)
        pwr = power_analysis_paired_iou(cur - base_ev_iou, target_delta=0.05)
        raw_p.append(w_res["p_value"])
        wilcoxon_rows.append(
            {
                "method_tag": tag,
                "wilcoxon_w": w_res["statistic"],
                "p_value": w_res["p_value"],
                "rank_biserial_r": w_res["rank_biserial_r"],
                **bsr,
                "required_n_events_delta005": pwr["required_n_events"],
            }
        )
    for row, hp in zip(wilcoxon_rows, holm_bonferroni(raw_p), strict=True):
        row["p_holm"] = round(hp, 6)

    # Spatial block bootstrap with variogram-justified block size on representative event chip
    rep_s, rep_pred = max(
        preds_by_method["hsba+refined_lee"],
        key=lambda x: int(np.sum(x[0].label_raw == 1)),
    )
    valid_rep = (rep_s.label_raw != -1) & np.isfinite(rep_s.vh_db)
    err_field = (rep_pred.astype(np.float32) - (rep_s.label_raw == 1).astype(np.float32))
    vario = estimate_variogram_range_px(err_field, valid_mask=valid_rep, seed=seed)
    sbb_iou, sbb_ci = spatial_block_bootstrap_ci(
        rep_pred,
        rep_s.label_raw == 1,
        valid_rep,
        block_size_px=vario["range_px"],
        seed=seed,
    )

    # 5. Label-noise ceiling (Part E)
    all_labels = [s.label_raw for s in s11_samples]
    oracle_jitter = label_dilation_erosion_oracle(all_labels, radii=(1, 2))
    hsba_preds = [p for _, p in preds_by_method["hsba+refined_lee"]]
    tol_sweep = boundary_tolerance_oracle_sweep(hsba_preds, all_labels, tolerances=(0, 1, 2, 3, 5))
    ceiling_iou = oracle_jitter["mean_jitter_1px_iou"]

    # 6. Save Parquet, JSON summary, and M10 v2 figures (Rule 7: config hash + dataset|split|method|N)
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    df_chips.to_parquet(out_dir / "v2_chips.parquet", index=False)
    df_events.to_parquet(out_dir / "v2_events.parquet", index=False)
    df_loeo.to_parquet(out_dir / "v2_loeo.parquet", index=False)

    fig_path = figures_dir / f"v2_event_iou_ceiling_{cfg_hash}.png"
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    tags = [r["method_tag"] for r in agg_summary]
    means = [r["event_iou_mean"] for r in agg_summary]
    lo_err = [r["event_iou_mean"] - r["event_iou_ci"][0] for r in agg_summary]
    hi_err = [r["event_iou_ci"][1] - r["event_iou_mean"] for r in agg_summary]
    x = np.arange(len(tags))
    ax.bar(x, means, yerr=[lo_err, hi_err], capsize=4, color="#2b6cb0", alpha=0.88)
    ax.axhline(
        ceiling_iou,
        color="#c53030",
        linestyle="--",
        linewidth=1.6,
        label=f"Label-Noise Ceiling (±1 px oracle IoU = {ceiling_iou:.3f})",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(tags, rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Pooled Event-Level IoU (95% Event Bootstrap CI)")
    ax.set_ylim(0.0, 1.0)
    ax.set_title(
        f"Sen1Floods11 | HandLabeled All-Events | Classical Pipelines | N={len(all_events)} events ({len(s11_samples)} chips) [cfg:{cfg_hash}]",
        fontsize=9,
    )
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)

    summary = {
        "config_hash": cfg_hash,
        "n_sen1floods11_chips": len(s11_samples),
        "n_sen1floods11_events": len(all_events),
        "n_near_empty_chips": int(df_chips[df_chips["method_tag"] == "otsu+refined_lee"]["is_near_empty"].sum()),
        "event_summary": agg_summary,
        "loeo_mean_iou": round(float(df_loeo["iou"].mean()), 4),
        "loeo_events": loeo_rows,
        "ood_summary": ood_rows,
        "lmm_comparisons": lmm_results,
        "wilcoxon_bayesian_power": wilcoxon_rows,
        "spatial_block_bootstrap": {
            "chip_id": rep_s.chip_id,
            "variogram_range_px": vario["range_px"],
            "sbb_iou": sbb_iou,
            "sbb_ci": list(sbb_ci),
        },
        "label_noise_ceiling": {**oracle_jitter, **tol_sweep},
        "figure_path": str(fig_path),
    }
    (out_dir / "v2_m10_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
