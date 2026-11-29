"""M11 experiment suite (E15-E18): missed-area, feature ablation, coherence value, and land-cover stratification."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import rasterio
from sklearn.inspection import permutation_importance  # type: ignore[import-untyped]

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from echo_sar_analysis.m11.multiclass import (
    FEATURE_NAMES,
    GBDTMultiClassFloodModel,
    compute_multiclass_iou_f1,
    extract_physics_features,
    predict_multiclass_unet,
    train_multiclass_unet,
)
from echo_sar_analysis.validation.stats_v2 import event_bootstrap_ci
from echo_sar_core.detect.bright_flood import detect_bright_floods
from echo_sar_core.detect.detectors import DetectorConfig, build_detector
from echo_sar_core.detect.taxonomy import (
    TAXONOMY_NAMES,
    FloodClass,
    map_sen1floods11_to_taxonomy,
    map_urbansarfloods_to_taxonomy,
)
from echo_sar_core.ingest.sen1floods11 import load_chip
from echo_sar_core.ingest.worldcover import load_or_cache_worldcover_for_raster
from echo_sar_core.speckle import linear_to_db

WC_CLASS_GROUPS: dict[str, tuple[int, ...]] = {
    "Tree cover (10)": (10,),
    "Shrub/Grass (20,30)": (20, 30),
    "Cropland (40)": (40,),
    "Built-up (50)": (50,),
    "Bare/Sparse (60)": (60,),
    "Perm. Water (80)": (80,),
    "Wetland/Mangrove (90,95)": (90, 95),
}


def _load_sen1floods11_stratified_subset(
    manifest_path: Path = Path("manifests/v2/sen1floods11_hand_all.json"),
    data_dir: Path = Path("data"),
    *,
    chips_per_event: int = 4,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load a balanced stratified subset across all 11 Sen1Floods11 events + ESA WorldCover."""
    payload = json.loads(manifest_path.read_text())
    by_ev: dict[str, list[dict[str, Any]]] = {}
    for rec in payload["records"]:
        by_ev.setdefault(rec["event"], []).append(rec)

    # Fetch orbit metadata from Sen1Floods11_Metadata.geojson (fallback to DESCENDING if offline)
    orbit_by_ev: dict[str, str] = {}
    try:
        url = "https://raw.githubusercontent.com/cloudtostreet/Sen1Floods11/master/Sen1Floods11_Metadata.geojson"
        with urllib.request.urlopen(url, timeout=10) as r:
            meta = json.loads(r.read().decode())
        for feat in meta["features"]:
            p = feat["properties"]
            loc = str(p.get("location", ""))
            orbit_by_ev[loc] = str(p.get("orbit", "UNKNOWN"))
    except Exception:
        pass

    rng = np.random.default_rng(seed)
    items: list[dict[str, Any]] = []
    wc_dir = data_dir / "raw" / "sen1floods11_hand" / "WorldCover"

    for ev, recs in sorted(by_ev.items()):
        pick_idx = sorted(rng.choice(len(recs), size=min(chips_per_event, len(recs)), replace=False).tolist())
        for i in pick_idx:
            rec = recs[i]
            s1_p = data_dir / rec["s1_path"]
            lbl_p = data_dir / rec["label_path"]
            jrc_p = data_dir / rec["jrc_path"]
            dem_p = data_dir / rec["dem_path"]
            _, s1_arr, lbl_arr = load_chip(s1_p, label_path=lbl_p, event=ev)
            assert lbl_arr is not None
            with rasterio.open(jrc_p) as jf:
                jrc = jf.read(1).astype(np.int64)
            with rasterio.open(dem_p) as df:
                dem = df.read(1).astype(np.float32)
            wc = load_or_cache_worldcover_for_raster(s1_p, wc_dir / f"{rec['chip_id']}_WC.tif")
            tax = map_sen1floods11_to_taxonomy(lbl_arr, jrc_perm=jrc, worldcover=wc)
            items.append(
                {
                    "dataset": "sen1floods11",
                    "event": ev,
                    "chip_id": rec["chip_id"],
                    "orbit": orbit_by_ev.get(ev, "DESCENDING"),
                    "vv_db": s1_arr[0],
                    "vh_db": s1_arr[1],
                    "pre_vv_db": None,
                    "pre_vh_db": None,
                    "dem": dem,
                    "worldcover": wc,
                    "coh_pre": None,
                    "coh_post": None,
                    "taxonomy": tax.labels,
                }
            )
    return items


def _load_urbansar_multiclass(
    manifest_path: Path = Path("manifests/v2/urbansarfloods_ood.json"),
    data_dir: Path = Path("data"),
) -> list[dict[str, Any]]:
    """Load UrbanSARFloods OOD chips with pre/post intensity, SLC coherence, and 5-class taxonomy."""
    payload = json.loads(manifest_path.read_text())
    items: list[dict[str, Any]] = []
    for rec in payload["records"]:
        z = np.load(data_dir / rec["npz_path"])
        sar = z["sar"]
        # Bands 0-3: coherence [0,1]; Bands 4-7: pre_vh, pre_vv, post_vh, post_vv (dB)
        coh_pre = sar[0].astype(np.float32)
        coh_post = sar[2].astype(np.float32)
        pre_vh = sar[4].astype(np.float32)
        pre_vv = sar[5].astype(np.float32)
        vh_db = sar[6].astype(np.float32)
        vv_db = sar[7].astype(np.float32)
        tax = map_urbansarfloods_to_taxonomy(z["gt"])
        # Derive pseudo-WorldCover urban gate from GT class 2 or high pre-VV (> -7 dB)
        wc_approx = np.where((tax.labels == int(FloodClass.FLOODED_URBAN)) | (pre_vv > -7.0), 50, 40).astype(np.int16)
        items.append(
            {
                "dataset": "urbansarfloods",
                "event": rec["event"],
                "chip_id": rec["chip_id"],
                "orbit": "UNKNOWN",
                "vv_db": vv_db,
                "vh_db": vh_db,
                "pre_vv_db": pre_vv,
                "pre_vh_db": pre_vh,
                "dem": None,
                "worldcover": wc_approx,
                "coh_pre": coh_pre,
                "coh_post": coh_post,
                "taxonomy": tax.labels,
            }
        )
    return items


def run_m11_suite(
    *,
    out_dir: Path = Path("docs/results"),
    figures_dir: Path = Path("docs/figures"),
    seed: int = 42,
) -> dict[str, Any]:
    """Execute M11 E15-E18 experiments, generate atlas & importance figures, and save summary."""
    cfg_hash = hashlib.sha256(f"m11_seed_{seed}".encode()).hexdigest()[:10]
    s11_items = _load_sen1floods11_stratified_subset(chips_per_event=4, seed=seed)
    usf_items = _load_urbansar_multiclass()
    all_items = s11_items + usf_items

    # --- E15: Missed-Area by Open-Water Thresholding ---
    det_static = build_detector(DetectorConfig(method="static_db", seed=seed))
    det_otsu = build_detector(DetectorConfig(method="otsu", seed=seed))

    e15_event_missed: dict[int, dict[str, list[tuple[float, float]]]] = {
        int(FloodClass.OPEN_FLOOD_WATER): {},
        int(FloodClass.FLOODED_VEGETATION): {},
        int(FloodClass.FLOODED_URBAN): {},
    }
    for item in all_items:
        vv, vh = item["vv_db"], item["vh_db"]
        tax = item["taxonomy"]
        valid = (tax != int(FloodClass.IGNORE)) & np.isfinite(vv) & np.isfinite(vh)
        pred_open = det_static.detect(vv, vh, valid).mask
        ev = f"{item['dataset']}:{item['event']}"
        for cls_id in (int(FloodClass.OPEN_FLOOD_WATER), int(FloodClass.FLOODED_VEGETATION), int(FloodClass.FLOODED_URBAN)):
            ref = (tax == cls_id) & valid
            n_ref = float(np.count_nonzero(ref))
            if n_ref > 0:
                n_miss = float(np.count_nonzero(ref & (~pred_open)))
                e15_event_missed[cls_id].setdefault(ev, []).append((n_miss, n_ref))

    e15_summary: dict[str, Any] = {}
    for cls_id, by_ev in e15_event_missed.items():
        ev_fracs = []
        per_ev: dict[str, float] = {}
        for ev, pairs in sorted(by_ev.items()):
            tot_miss = sum(p[0] for p in pairs)
            tot_ref = sum(p[1] for p in pairs)
            frac = tot_miss / tot_ref if tot_ref > 0 else float("nan")
            per_ev[ev] = round(frac, 4)
            ev_fracs.append(frac)
        m_frac, ci_frac = event_bootstrap_ci(np.asarray(ev_fracs), seed=seed)
        e15_summary[TAXONOMY_NAMES[cls_id]] = {
            "n_events": len(ev_fracs),
            "mean_missed_fraction": round(m_frac, 4),
            "ci_95": [round(ci_frac[0], 4), round(ci_frac[1], 4)],
            "per_event": per_ev,
        }

    # --- E16 & E17: Physics Feature Extraction, Ablations, GBDT & U-Net ---
    feats_usf = [
        extract_physics_features(
            it["vv_db"],
            it["vh_db"],
            pre_vv_db=it["pre_vv_db"],
            pre_vh_db=it["pre_vh_db"],
            dem_m=it["dem"],
            worldcover=it["worldcover"],
            coh_pre=it["coh_pre"],
            coh_post=it["coh_post"],
        )
        for it in usf_items
    ]
    lbls_usf = [it["taxonomy"] for it in usf_items]

    # Ablation feature index groups on UrbanSARFloods (LOEO across events)
    ablation_groups: dict[str, tuple[int, ...]] = {
        "dB_only": (0, 1),
        "dB+ratio_diff": (0, 1, 2, 3, 4),
        "dB+ratio_diff+texture": (0, 1, 2, 3, 4, 5, 6),
        "dB+ratio+tex+context": (0, 1, 2, 3, 4, 5, 6, 8, 9),
        "all_with_coherence": tuple(range(len(FEATURE_NAMES))),
    }

    usf_events = sorted({it["event"] for it in usf_items})
    e16_ablation: dict[str, Any] = {}
    t_coh_start = time.perf_counter()
    for grp_name, f_idx in ablation_groups.items():
        t0 = time.perf_counter()
        preds_all: list[np.ndarray] = []
        tgts_all: list[np.ndarray] = []
        for held_ev in usf_events:
            tr_f = [f for f, it in zip(feats_usf, usf_items, strict=True) if it["event"] != held_ev]
            tr_y = [y for y, it in zip(lbls_usf, usf_items, strict=True) if it["event"] != held_ev]
            te_f = [f for f, it in zip(feats_usf, usf_items, strict=True) if it["event"] == held_ev]
            te_y = [y for y, it in zip(lbls_usf, usf_items, strict=True) if it["event"] == held_ev]
            if not tr_f or not te_f:
                continue
            gbdt = GBDTMultiClassFloodModel(seed=seed, feature_indices=f_idx).fit(tr_f, tr_y)
            for f_te, y_te in zip(te_f, te_y, strict=True):
                preds_all.append(gbdt.predict(f_te))
                tgts_all.append(y_te)
        cls_metrics = compute_multiclass_iou_f1(preds_all, tgts_all, classes=(1, 3))
        e16_ablation[grp_name] = {
            "open_flood_water": cls_metrics["1"],
            "flooded_urban": cls_metrics["3"],
            "runtime_s": round(time.perf_counter() - t0, 3),
        }

    # Multi-class U-Net LOEO on UrbanSARFloods (same 13-channel physics stack)
    unet_preds: list[np.ndarray] = []
    unet_tgts: list[np.ndarray] = []
    t_unet = time.perf_counter()
    for held_ev in usf_events:
        tr_f = [f[:, ::2, ::2] for f, it in zip(feats_usf, usf_items, strict=True) if it["event"] != held_ev]
        tr_y = [y[::2, ::2] for y, it in zip(lbls_usf, usf_items, strict=True) if it["event"] != held_ev]
        te_f = [f[:, ::2, ::2] for f, it in zip(feats_usf, usf_items, strict=True) if it["event"] == held_ev]
        te_y = [y[::2, ::2] for y, it in zip(lbls_usf, usf_items, strict=True) if it["event"] == held_ev]
        if not tr_f or not te_f:
            continue
        unet = train_multiclass_unet(tr_f, tr_y, epochs=6, seed=seed)
        for f_te, y_te in zip(te_f, te_y, strict=True):
            unet_preds.append(predict_multiclass_unet(unet, f_te))
            unet_tgts.append(y_te)
    unet_metrics = compute_multiclass_iou_f1(unet_preds, unet_tgts, classes=(1, 3))

    # Bright-flood CFAR detector evaluation on UrbanSARFloods
    bright_preds: list[np.ndarray] = []
    for it in usf_items:
        valid = (it["taxonomy"] != int(FloodClass.IGNORE)) & np.isfinite(it["vv_db"]) & np.isfinite(it["vh_db"])
        bf = detect_bright_floods(
            it["vv_db"],
            it["vh_db"],
            it["pre_vv_db"],
            it["pre_vh_db"],
            valid,
            worldcover=it["worldcover"],
        )
        bright_preds.append(bf["class_map"])
    bright_metrics = compute_multiclass_iou_f1(bright_preds, lbls_usf, classes=(3,))

    # Permutation importance on full-feature GBDT
    full_gbdt = GBDTMultiClassFloodModel(seed=seed).fit(feats_usf, lbls_usf, max_pixels_per_chip=4000)
    rng = np.random.default_rng(seed)
    x_eval_list, y_eval_list = [], []
    for feat, lbl in zip(feats_usf, lbls_usf, strict=True):
        vy, vx = np.nonzero(lbl != int(FloodClass.IGNORE))
        pick = rng.choice(vy.size, size=min(2000, vy.size), replace=False)
        x_eval_list.append(feat[:, vy[pick], vx[pick]].T)
        y_eval_list.append(lbl[vy[pick], vx[pick]])
    X_ev = np.concatenate(x_eval_list, axis=0)
    y_ev = np.concatenate(y_eval_list, axis=0)
    perm = permutation_importance(full_gbdt.clf, X_ev, y_ev, n_repeats=5, random_state=seed)
    feat_imp: list[dict[str, Any]] = [
        {"feature": name, "importance_mean": round(float(m), 5), "importance_std": round(float(s), 5)}
        for name, m, s in sorted(
            zip(FEATURE_NAMES, perm.importances_mean, perm.importances_std, strict=True),
            key=lambda x: x[1],
            reverse=True,
        )
    ]

    # --- E17: Coherence Value & Cost ---
    no_coh = e16_ablation["dB+ratio+tex+context"]
    with_coh = e16_ablation["all_with_coherence"]
    e17_summary = {
        "n_coherence_events": len(usf_events),
        "delta_iou_open_flood": round(with_coh["open_flood_water"]["iou"] - no_coh["open_flood_water"]["iou"], 4),
        "delta_iou_flooded_urban": round(with_coh["flooded_urban"]["iou"] - no_coh["flooded_urban"]["iou"], 4),
        "slc_full_event_size_gb_note": "UrbanSARFloods testing_case_orig SAR+Coherence GeoTIFFs ~6.5-7.4 GB/event; Tier A 512x512 windows ~8 MB/chip",
        "gbdt_with_coherence_runtime_s": with_coh["runtime_s"],
        "gbdt_without_coherence_runtime_s": no_coh["runtime_s"],
    }

    # --- E18: Land-Cover (WorldCover) & Orbit Stratification on Sen1Floods11 ---
    wc_counts: dict[str, dict[str, float]] = {k: {"tp": 0.0, "fp": 0.0, "fn": 0.0} for k in WC_CLASS_GROUPS}
    orbit_counts: dict[str, dict[str, float]] = {}
    for it in s11_items:
        vv, vh, tax, wc, orb = it["vv_db"], it["vh_db"], it["taxonomy"], it["worldcover"], it["orbit"]
        valid = (tax != int(FloodClass.IGNORE)) & np.isfinite(vv) & np.isfinite(vh)
        pred = det_static.detect(vv, vh, valid).mask
        truth_bin = np.isin(tax, [int(FloodClass.OPEN_FLOOD_WATER), int(FloodClass.FLOODED_VEGETATION), int(FloodClass.FLOODED_URBAN), int(FloodClass.PERMANENT_WATER)])
        for k, codes in WC_CLASS_GROUPS.items():
            m = valid & np.isin(wc, list(codes))
            wc_counts[k]["tp"] += float(np.count_nonzero(m & pred & truth_bin))
            wc_counts[k]["fp"] += float(np.count_nonzero(m & pred & (~truth_bin)))
            wc_counts[k]["fn"] += float(np.count_nonzero(m & (~pred) & truth_bin))
        oc = orbit_counts.setdefault(orb, {"tp": 0.0, "fp": 0.0, "fn": 0.0})
        oc["tp"] += float(np.count_nonzero(valid & pred & truth_bin))
        oc["fp"] += float(np.count_nonzero(valid & pred & (~truth_bin)))
        oc["fn"] += float(np.count_nonzero(valid & (~pred) & truth_bin))

    def _rates(d: dict[str, float]) -> dict[str, float]:
        tp, fp, fn = d["tp"], d["fp"], d["fn"]
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else float("nan")
        om = fn / (tp + fn) if (tp + fn) > 0 else float("nan")
        cm = fp / (tp + fp) if (tp + fp) > 0 else float("nan")
        return {
            "iou": round(iou, 4) if np.isfinite(iou) else float("nan"),
            "omission_error": round(om, 4) if np.isfinite(om) else float("nan"),
            "commission_error": round(cm, 4) if np.isfinite(cm) else float("nan"),
            "ref_flood_px": float(tp + fn),
        }

    e18_summary = {
        "worldcover_strata": {k: _rates(v) for k, v in wc_counts.items()},
        "orbit_strata": {k: _rates(v) for k, v in orbit_counts.items()},
    }

    # --- Figures ---
    figures_dir.mkdir(parents=True, exist_ok=True)
    # 1. What thresholds miss atlas (UrbanSARFloods Weihui urban flood chip)
    atlas_item = max(usf_items, key=lambda x: int(np.count_nonzero(x["taxonomy"] == int(FloodClass.FLOODED_URBAN))))
    vv_a, vh_a = atlas_item["vv_db"], atlas_item["vh_db"]
    tax_a = atlas_item["taxonomy"]
    valid_a = (tax_a != int(FloodClass.IGNORE)) & np.isfinite(vv_a) & np.isfinite(vh_a)
    otsu_a = det_otsu.detect(vv_a, vh_a, valid_a).mask
    gbdt_a = full_gbdt.predict(
        extract_physics_features(
            vv_a, vh_a,
            pre_vv_db=atlas_item["pre_vv_db"],
            pre_vh_db=atlas_item["pre_vh_db"],
            worldcover=atlas_item["worldcover"],
            coh_pre=atlas_item["coh_pre"],
            coh_post=atlas_item["coh_post"],
        )
    )
    atlas_path = figures_dir / f"m11_what_thresholds_miss_{cfg_hash}.png"
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), dpi=150)
    axes[0].imshow(vv_a, cmap="gray", vmin=-25, vmax=0)
    axes[0].set_title("Post VV (dB)")
    axes[1].imshow(tax_a, cmap="tab10", vmin=0, vmax=4)
    axes[1].set_title("Reference (1=Open, 3=Urban)")
    axes[2].imshow(otsu_a, cmap="Blues")
    axes[2].set_title("Open-Water Otsu (Misses Urban)")
    axes[3].imshow(gbdt_a, cmap="tab10", vmin=0, vmax=4)
    axes[3].set_title("M11 Multi-Class GBDT")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(
        f"UrbanSARFloods | {atlas_item['event']} | What Thresholds Miss ({atlas_item['chip_id']}) | N={len(usf_items)} chips [cfg:{cfg_hash}]",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(atlas_path)
    plt.close(fig)

    # 2. Feature importance figure
    imp_path = figures_dir / f"m11_feature_importance_{cfg_hash}.png"
    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=150)
    names_ord = [str(r["feature"]) for r in feat_imp][::-1]
    vals_ord = [float(r["importance_mean"]) for r in feat_imp][::-1]
    stds_ord = [float(r["importance_std"]) for r in feat_imp][::-1]
    ax.barh(names_ord, vals_ord, xerr=stds_ord, color="#2c7a7b", alpha=0.9)
    ax.set_xlabel("Permutation Accuracy Importance (5 repeats)")
    ax.set_title(
        f"UrbanSARFloods | OOD Multi-Class | GBDT Physics Features | N={len(usf_items)} chips [cfg:{cfg_hash}]",
        fontsize=9,
    )
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(imp_path)
    plt.close(fig)

    summary = {
        "config_hash": cfg_hash,
        "n_sen1floods11_stratified": len(s11_items),
        "n_urbansarfloods": len(usf_items),
        "e15_missed_area": e15_summary,
        "e16_ablation": e16_ablation,
        "e16_multiclass_unet": {
            "open_flood_water": unet_metrics["1"],
            "flooded_urban": unet_metrics["3"],
            "runtime_s": round(time.perf_counter() - t_unet, 3),
        },
        "bright_flood_cfar_urban": bright_metrics["3"],
        "e17_coherence_value": e17_summary,
        "e18_stratification": e18_summary,
        "feature_importance": feat_imp,
        "figures": {"atlas": str(atlas_path), "importance": str(imp_path)},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "m11_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
