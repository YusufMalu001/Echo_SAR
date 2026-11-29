"""M17 experiment suite (E38-E40): ECHO-C robustness curves, explainability, and 200-chip failure taxonomy."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import matplotlib
import numpy as np
import pandas as pd
import rasterio

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from echo_c import CORRUPTION_TYPES, apply_sar_corruption
from echo_sar_analysis.m11.multiclass import (
    GBDTMultiClassFloodModel,
    extract_physics_features,
    train_multiclass_unet,
)
from echo_sar_analysis.m17.explain import (
    check_gradcam_weight_randomization_sanity,
    compute_tree_shap_approx,
    compute_unet_gradcam,
    deletion_insertion_curves,
)
from echo_sar_analysis.validation.metrics import compute_boundary_f1, compute_confusion_counts
from echo_sar_analysis.validation.runner_v2 import load_sen1floods11_hand_samples
from echo_sar_core.detect.detectors import DetectorConfig, DetectorMethod, build_detector
from echo_sar_core.ingest.sen1floods11 import load_chip
from echo_sar_core.ingest.worldcover import load_or_cache_worldcover_for_raster


def _ece_binary(probs: np.ndarray, truth: np.ndarray, valid: np.ndarray, n_bins: int = 10) -> float:
    p = probs[valid].ravel()
    y = truth[valid].ravel().astype(np.float64)
    if p.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:], strict=True):
        m = (p >= b0) & (p < b1 if b1 < 1.0 else p <= b1)
        if np.any(m):
            ece += (np.sum(m) / p.size) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return round(float(ece), 4)


def run_m17_suite(
    *,
    out_dir: Path = Path("docs/results"),
    figures_dir: Path = Path("docs/figures"),
    data_dir: Path = Path("data"),
    seed: int = 42,
) -> dict[str, Any]:
    """Run E38 (ECHO-C robustness), E39 (explainability + sanity), and E40 (200-chip failure taxonomy)."""
    cfg_hash = hashlib.sha256(f"m17_seed_{seed}".encode()).hexdigest()[:10]
    s11_all = load_sen1floods11_hand_samples()

    # Stratified 22 chips (2/event x 11 events) for E38
    by_ev: dict[str, list[Any]] = {}
    for s in s11_all:
        by_ev.setdefault(s.event, []).append(s)
    s11_sub = [s for ev in sorted(by_ev) for s in by_ev[ev][:2]]

    # Train M11 GBDT & MultiClassFloodUNet on 8 chips for E38/E39
    train_s = s11_sub[:8]
    tr_feats = [
        extract_physics_features(s.vv_db, s.vh_db, dem_m=s.dem) for s in train_s
    ]
    tr_lbls = [
        np.where(s.label_raw == -1, -1, (s.label_raw == 1).astype(np.int64)) for s in train_s
    ]
    gbdt = GBDTMultiClassFloodModel(seed=seed, max_iter=30).fit(tr_feats, tr_lbls, max_pixels_per_chip=2000)
    unet = train_multiclass_unet(
        [f[:, ::2, ::2] for f in tr_feats], [y[::2, ::2] for y in tr_lbls], epochs=4, seed=seed
    )

    # --- E38: ECHO-C Robustness Curves (severities 1..5 across 7 corruptions) ---
    classical_methods: tuple[DetectorMethod, ...] = ("static_db", "otsu", "kittler_illingworth", "hsba")
    e38_records: list[dict[str, Any]] = []
    for corr in CORRUPTION_TYPES:
        for sev in (1, 2, 3, 4, 5):
            corrupted = [
                apply_sar_corruption(s.vv_db, s.vh_db, corr, severity=sev, seed=seed + i)
                for i, s in enumerate(s11_sub)
            ]
            for m_name in (*classical_methods, "gbdt", "unet"):
                tp = fp = fn = 0.0
                bf1s, eces = [], []
                for idx_c, (s, (vv_c, vh_c)) in enumerate(zip(s11_sub, corrupted, strict=True)):
                    valid = (s.label_raw != -1) & np.isfinite(vv_c) & np.isfinite(vh_c)
                    truth = (s.label_raw == 1) & valid
                    if m_name == "gbdt":
                        f_c = extract_physics_features(vv_c, vh_c, dem_m=s.dem)
                        pred = (gbdt.predict(f_c) == 1) & valid
                        prob = pred.astype(np.float64)
                    elif m_name == "unet":
                        f_c = extract_physics_features(vv_c, vh_c, dem_m=s.dem)[:, ::2, ::2]
                        import torch
                        unet.eval()
                        xm = ((f_c - unet._norm_mean.numpy()) / unet._norm_std.numpy()).astype(np.float32)  # type: ignore[operator]
                        with torch.no_grad():
                            pr = torch.softmax(unet(torch.from_numpy(xm[None, ...])), dim=1)[0, 1].numpy()
                        pred_2x = pr >= 0.5
                        pred = np.repeat(np.repeat(pred_2x, 2, axis=0), 2, axis=1) & valid
                        prob = np.repeat(np.repeat(pr, 2, axis=0), 2, axis=1)
                    else:
                        det = build_detector(DetectorConfig(method=cast(DetectorMethod, m_name), seed=seed))
                        out = det.detect(vv_c, vh_c, valid)
                        pred = out.mask & valid
                        prob = out.confidence.astype(np.float64)
                    c = compute_confusion_counts(pred, s.label_raw)
                    tp += c["tp"]
                    fp += c["fp"]
                    fn += c["fn"]
                    if np.any(truth):
                        bf1s.append(compute_boundary_f1(pred, truth, valid, tolerance_px=2))
                    if idx_c < 4:
                        eces.append(_ece_binary(prob, truth, valid))
                iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
                e38_records.append(
                    {
                        "corruption": corr,
                        "severity": sev,
                        "method": m_name,
                        "pooled_iou": round(iou, 4),
                        "boundary_f1_2px": round(float(np.mean(bf1s)), 4) if bf1s else 0.0,
                        "ece": round(float(np.mean(eces)), 4) if eces else 0.0,
                    }
                )

    df_e38 = pd.DataFrame(e38_records)
    ranking = (
        df_e38.groupby("method")["pooled_iou"]
        .mean()
        .sort_values(ascending=False)
        .round(4)
        .to_dict()
    )

    # --- E39: Explainability & Sanity Check ---
    exp_sample = max(s11_sub, key=lambda x: int(np.count_nonzero(x.label_raw == 1)))
    f_exp = extract_physics_features(exp_sample.vv_db, exp_sample.vh_db, dem_m=exp_sample.dem)[:, ::2, ::2]
    gradcam = compute_unet_gradcam(unet, f_exp, target_class=1)
    sanity = check_gradcam_weight_randomization_sanity(unet, f_exp, target_class=1, seed=seed)
    del_ins = deletion_insertion_curves(unet, f_exp, gradcam, target_class=1, seed=seed)
    X_shap = np.concatenate([f[:, ::4, ::4].reshape(f.shape[0], -1).T for f in tr_feats[:3]], axis=0)
    tree_shap = compute_tree_shap_approx(gbdt, X_shap, seed=seed)

    # --- E40: Failure Taxonomy on Top-200 Highest-Error Chips ---
    df_chips = pd.read_parquet(out_dir / "v2_chips.parquet")
    df_sub = df_chips[df_chips["method_tag"] == "static_db+none"].copy()
    df_sub["err_score"] = df_sub["fp"] + df_sub["fn"]
    top200 = df_sub.sort_values("err_score", ascending=False).head(200)

    manifest = json.loads(Path("manifests/v2/sen1floods11_hand_all.json").read_text())
    rec_map = {r["chip_id"]: r for r in manifest["records"]}
    wc_dir = data_dir / "raw" / "sen1floods11_hand" / "WorldCover"
    det_s = build_detector(DetectorConfig(method="static_db", seed=seed))

    taxonomy_counts: dict[str, int] = {
        "label_error_near_empty": 0,
        "permanent_water": 0,
        "terrain": 0,
        "vegetation": 0,
        "urban": 0,
        "shadow_or_nodata": 0,
        "registration": 0,
        "wind_roughened_water": 0,
    }

    for _, row in top200.iterrows():
        cid = str(row["chip_id"])
        if float(row["is_near_empty"]) == 1.0:
            taxonomy_counts["label_error_near_empty"] += 1
            continue
        rec = rec_map[cid]
        _, s1_arr, lbl_arr = load_chip(data_dir / rec["s1_path"], label_path=data_dir / rec["label_path"])
        assert lbl_arr is not None
        with rasterio.open(data_dir / rec["jrc_path"]) as jf:
            jrc = jf.read(1) == 1
        with rasterio.open(data_dir / rec["dem_path"]) as df:
            dem = df.read(1).astype(np.float32)

        vv, vh = s1_arr[0], s1_arr[1]
        valid = (lbl_arr != -1) & np.isfinite(vv) & np.isfinite(vh)
        pred = det_s.detect(vv, vh, valid).mask
        fp_m = valid & pred & (lbl_arr == 0)
        fn_m = valid & (~pred) & (lbl_arr == 1)

        nan_frac = float(np.mean(~np.isfinite(vv) | ~np.isfinite(vh)))
        fp_tot = max(1, int(np.count_nonzero(fp_m)))
        fn_tot = max(1, int(np.count_nonzero(fn_m)))

        # Check cached WorldCover if present, else fallback to DEM/JRC/SAR rules
        wc_p = wc_dir / f"{cid}_WC.tif"
        wc = None
        if wc_p.exists():
            with rasterio.open(wc_p) as wf:
                wc = wf.read(1)

        gy, gx = np.gradient(dem.astype(np.float64), 10.0)
        steep = np.degrees(np.arctan(np.hypot(gx, gy))) > 10.0

        if nan_frac > 0.02:
            taxonomy_counts["shadow_or_nodata"] += 1
        elif np.count_nonzero(fp_m & jrc) / fp_tot > 0.25:
            taxonomy_counts["permanent_water"] += 1
        elif np.count_nonzero(fp_m & steep) / fp_tot > 0.15:
            taxonomy_counts["terrain"] += 1
        elif wc is not None and np.count_nonzero((fp_m | fn_m) & (wc == 50)) / (fp_tot + fn_tot) > 0.10:
            taxonomy_counts["urban"] += 1
        elif wc is not None and np.count_nonzero(fn_m & np.isin(wc, [10, 20, 30, 40, 90, 95])) / fn_tot > 0.35:
            taxonomy_counts["vegetation"] += 1
        elif np.count_nonzero(fn_m & (vh > -16.0)) / fn_tot > 0.45:
            # High backscatter inside reference water = wind-roughened water or emergent vegetation
            taxonomy_counts["vegetation" if np.mean(vv[fn_m] > -10.0) > 0.3 else "wind_roughened_water"] += 1
        else:
            # Check +-3 px shift gain
            base_iou = float(row["iou"]) if np.isfinite(row["iou"]) else 0.0
            best_s = base_iou
            for dy, dx in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                sh = np.roll(pred, shift=(dy, dx), axis=(0, 1))
                c = compute_confusion_counts(sh, lbl_arr)
                j = c["tp"] / (c["tp"] + c["fp"] + c["fn"]) if (c["tp"] + c["fp"] + c["fn"]) > 0 else 0.0
                best_s = max(best_s, j)
            if best_s - base_iou > 0.04:
                taxonomy_counts["registration"] += 1
            else:
                taxonomy_counts["wind_roughened_water"] += 1

    # --- Figures ---
    figures_dir.mkdir(parents=True, exist_ok=True)
    # 1. Robustness curves (mean across corruptions vs severity 1..5)
    fig1 = figures_dir / f"m17_robustness_curves_{cfg_hash}.png"
    fig, ax = plt.subplots(figsize=(8.5, 4.4), dpi=150)
    for m_name, grp in df_e38.groupby("method"):
        sev_means = grp.groupby("severity")["pooled_iou"].mean()
        ax.plot(sev_means.index, sev_means.values, marker="o", label=f"{m_name} (mean={ranking[m_name]:.3f})")
    ax.set_xlabel("ECHO-C Corruption Severity (1-5)")
    ax.set_ylabel("Mean Pooled IoU Across 7 Corruptions")
    ax.set_title(f"Sen1Floods11 | ECHO-C Robustness (E38) | N={len(s11_sub)} chips [cfg:{cfg_hash}]", fontsize=9)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig1)
    plt.close(fig)

    # 2. Explainability + Deletion/Insertion + Failure Taxonomy
    fig2 = figures_dir / f"m17_explain_and_taxonomy_{cfg_hash}.png"
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.0), dpi=150)
    ax1.imshow(gradcam, cmap="inferno")
    ax1.set_title(f"U-Net Grad-CAM ({exp_sample.chip_id})\nSanity r={sanity['spearman_corr_after_randomization']}")
    ax1.axis("off")

    ax2.plot(del_ins["fractions"], del_ins["deletion_attr"], marker="o", label=f"Del Grad-CAM (AUC={del_ins['auc_deletion_attr']:.3f})")
    ax2.plot(del_ins["fractions"], del_ins["deletion_random"], marker="s", linestyle="--", label=f"Del Random (AUC={del_ins['auc_deletion_random']:.3f})")
    ax2.plot(del_ins["fractions"], del_ins["insertion_attr"], marker="^", label=f"Ins Grad-CAM (AUC={del_ins['auc_insertion_attr']:.3f})")
    ax2.set_xlabel("Fraction of Pixels Masked/Inserted")
    ax2.set_ylabel("Mean Flood Prob")
    ax2.set_title("Faithfulness (E39)")
    ax2.legend(fontsize=7)
    ax2.grid(alpha=0.25)

    cats = list(taxonomy_counts.keys())
    cnts = [taxonomy_counts[c] for c in cats]
    ax3.barh(cats, cnts, color="#805ad5")
    ax3.set_xlabel("Chip Count (Total = 200)")
    ax3.set_title("Top-200 Failure Taxonomy (E40)")
    ax3.grid(axis="x", alpha=0.25)
    fig.suptitle(f"Sen1Floods11 | M17 Explainability & Failure Analysis | N=200 chips [cfg:{cfg_hash}]", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig2)
    plt.close(fig)

    summary = {
        "config_hash": cfg_hash,
        "e38_robustness_ranking": ranking,
        "e38_records": e38_records,
        "e39_explainability": {
            "sample_chip": exp_sample.chip_id,
            "gradcam_sanity": sanity,
            "deletion_insertion": del_ins,
            "top_tree_shap": tree_shap[:6],
        },
        "e40_failure_taxonomy_top200": taxonomy_counts,
        "note_m12_m13": "M12 (temporal HMM/BOCPD) and M13 (Tier B 16GB GPU foundation models) not yet executed; evaluated M4/M10 classical and M11 GBDT+UNet.",
        "figures": [str(fig1), str(fig2)],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "m17_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
