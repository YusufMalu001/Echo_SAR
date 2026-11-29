"""M14 experiment suite (E28-E31): conformal shift, recall CRC, selective prediction, and active learning."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
from echo_sar_analysis.validation.loeo import EventSample
from echo_sar_analysis.validation.runner_v2 import (
    load_kuro_siwo_ood_samples,
    load_sen1floods11_hand_samples,
    load_urbansarfloods_ood_samples,
)
from echo_sar_analysis.validation.stats_v2 import event_bootstrap_ci
from echo_sar_core.detect.detectors import DetectorConfig, build_detector

AL_BUDGETS: tuple[int, ...] = (1, 5, 10, 20)


def _sample_flood_probs_and_agreement(
    sample: EventSample,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth flood probability p_flood, 3-detector agreement, and valid mask."""
    vv = np.nan_to_num(sample.vv_db, nan=-20.0).astype(np.float32)
    vh = np.nan_to_num(sample.vh_db, nan=-25.0).astype(np.float32)
    valid = (sample.label_raw != -1) & np.isfinite(sample.vv_db) & np.isfinite(sample.vh_db)

    # Smooth logistic probability from VH/VV backscatter (fast, continuous, deterministic)
    logit = -0.38 * (vh + 18.5) - 0.12 * (vv + 12.5)
    p_flood = (1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))).astype(np.float64)

    # 3-detector ensemble agreement (static_db, otsu, kittler_illingworth)
    votes = np.zeros(vv.shape, dtype=np.float64)
    for m_name in ("static_db", "otsu", "kittler_illingworth"):
        det = build_detector(DetectorConfig(method=m_name, seed=seed))
        votes += det.detect(vv, vh, valid).mask.astype(np.float64)
    # Uncertainty = 1 - |2 * mean_vote - 1| in [0, 1] (0=unanimous, 1=split)
    ens_unc = 1.0 - np.abs(2.0 * (votes / 3.0) - 1.0)
    return p_flood, ens_unc, valid


def _subsample_pixels(
    samples: list[EventSample],
    probs_list: list[np.ndarray],
    valids_list: list[np.ndarray],
    *,
    per_chip: int = 400,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    feats, probs, lbls = [], [], []
    for s, p, v in zip(samples, probs_list, valids_list, strict=True):
        vy, vx = np.nonzero(v)
        if vy.size == 0:
            continue
        pick = rng.choice(vy.size, size=min(per_chip, vy.size), replace=False)
        yy, xx = vy[pick], vx[pick]
        f = np.column_stack([s.vv_db[yy, xx], s.vh_db[yy, xx], (s.vh_db - s.vv_db)[yy, xx]])
        feats.append(f)
        probs.append(p[yy, xx])
        lbls.append((s.label_raw[yy, xx] == 1).astype(np.int64))
    if not feats:
        return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
    return np.vstack(feats), np.concatenate(probs), np.concatenate(lbls)


def run_m14_suite(
    *,
    out_dir: Path = Path("docs/results"),
    figures_dir: Path = Path("docs/figures"),
    alpha: float = 0.10,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute E28-E31 across 11 Sen1Floods11 events + Kuro Siwo + UrbanSARFloods."""
    cfg_hash = hashlib.sha256(f"m14_alpha_{alpha}_seed_{seed}".encode()).hexdigest()[:10]
    s11 = load_sen1floods11_hand_samples()
    ks = load_kuro_siwo_ood_samples()
    usf = load_urbansarfloods_ood_samples()

    # Precompute probs & ensemble uncertainty once
    cache_s11 = [_sample_flood_probs_and_agreement(s, seed=seed) for s in s11]
    cache_ks = [_sample_flood_probs_and_agreement(s, seed=seed) for s in ks]
    cache_usf = [_sample_flood_probs_and_agreement(s, seed=seed) for s in usf]

    events = sorted({s.event for s in s11})
    e28_rows: list[dict[str, Any]] = []
    e29_rows: list[dict[str, Any]] = []
    e30_aurc: dict[str, list[float]] = {"entropy": [], "ensemble_disagreement": [], "conformal_set_size": []}
    aci = AdaptiveConformalInference(alpha_target=alpha, gamma=0.10, alpha_t=alpha)

    # --- E28, E29, E30 across 11 LOEO events ---
    for ev in events:
        tr_idx = [i for i, s in enumerate(s11) if s.event != ev]
        te_idx = [i for i, s in enumerate(s11) if s.event == ev]
        X_cal, p_cal, y_cal = _subsample_pixels(
            [s11[i] for i in tr_idx],
            [cache_s11[i][0] for i in tr_idx],
            [cache_s11[i][2] for i in tr_idx],
            per_chip=250,
            seed=seed,
        )
        X_te, p_te, y_te = _subsample_pixels(
            [s11[i] for i in te_idx],
            [cache_s11[i][0] for i in te_idx],
            [cache_s11[i][2] for i in te_idx],
            per_chip=600,
            seed=seed,
        )

        # 1. Split conformal
        q_split = split_conformal_calibrate(p_cal, y_cal, alpha=alpha)
        c_split, s_split = eval_conformal_coverage(*conformal_predict_sets(p_te, q_split)[:2], y_te)

        # 2. Mondrian (class-conditional)
        q0_m, q1_m = mondrian_conformal_calibrate(p_cal, y_cal, alpha=alpha)
        c_mond, s_mond = eval_conformal_coverage(*conformal_predict_sets(p_te, q0_m, q1_m)[:2], y_te)

        # 3. Weighted CP (covariate shift density ratio)
        q_w = weighted_conformal_calibrate(X_cal, p_cal, y_cal, X_te, alpha=alpha, seed=seed)
        c_w, s_w = eval_conformal_coverage(*conformal_predict_sets(p_te, q_w)[:2], y_te)

        # 4. Adaptive Conformal Inference (online sequential update)
        q_aci = split_conformal_calibrate(p_cal, y_cal, alpha=aci.alpha_t)
        c_aci, s_aci = eval_conformal_coverage(*conformal_predict_sets(p_te, q_aci)[:2], y_te)
        aci.step(1.0 - c_aci)

        # 5. K-shot event-level recalibration (K=2 chips from target event)
        k_chips = min(2, max(1, len(te_idx) // 4))
        _, p_k, y_k = _subsample_pixels(
            [s11[i] for i in te_idx[:k_chips]],
            [cache_s11[i][0] for i in te_idx[:k_chips]],
            [cache_s11[i][2] for i in te_idx[:k_chips]],
            per_chip=600,
            seed=seed,
        )
        _, p_rem, y_rem = _subsample_pixels(
            [s11[i] for i in te_idx[k_chips:]],
            [cache_s11[i][0] for i in te_idx[k_chips:]],
            [cache_s11[i][2] for i in te_idx[k_chips:]],
            per_chip=600,
            seed=seed,
        )
        q_kshot = split_conformal_calibrate(p_k, y_k, alpha=alpha)
        c_kshot, s_kshot = eval_conformal_coverage(*conformal_predict_sets(p_rem, q_kshot)[:2], y_rem)

        e28_rows.append(
            {
                "dataset": "sen1floods11",
                "event": ev,
                "split_cov": round(c_split, 4), "split_size": round(s_split, 4),
                "mondrian_cov": round(c_mond, 4), "mondrian_size": round(s_mond, 4),
                "weighted_cov": round(c_w, 4), "weighted_size": round(s_w, 4),
                "aci_cov": round(c_aci, 4), "aci_size": round(s_aci, 4),
                "kshot_cov": round(c_kshot, 4), "kshot_size": round(s_kshot, 4),
            }
        )

        # E29: CRC Recall Control (target FNR <= 0.10 -> recall >= 0.90)
        lam_crc = crc_recall_calibrate(p_cal, y_cal, target_fnr=alpha)
        pos_mask = y_te == 1
        fnr_uncal = float(np.mean(p_te[pos_mask] < 0.5)) if np.any(pos_mask) else 0.0
        fnr_crc = float(np.mean(p_te[pos_mask] < lam_crc)) if np.any(pos_mask) else 0.0
        e29_rows.append(
            {
                "event": ev,
                "lambda_crc": round(lam_crc, 4),
                "uncal_fnr": round(fnr_uncal, 4),
                "crc_fnr": round(fnr_crc, 4),
                "crc_recall": round(1.0 - fnr_crc, 4),
                "violated": fnr_crc > alpha,
            }
        )

        # E30: Selective Prediction AURC
        rng = np.random.default_rng(seed)
        ent_list, ens_list, csize_list, p_sel_list, y_sel_list = [], [], [], [], []
        for idx_c in te_idx:
            p_c, ens_c, v_c = cache_s11[idx_c]
            vy, vx = np.nonzero(v_c)
            pick = rng.choice(vy.size, size=min(400, vy.size), replace=False)
            p_sub = p_c[vy[pick], vx[pick]]
            ent_list.append(binary_entropy(p_sub))
            ens_list.append(ens_c[vy[pick], vx[pick]])
            _, _, sz = conformal_predict_sets(p_sub, q_split)
            csize_list.append(sz.astype(np.float64) + 0.01 * binary_entropy(p_sub))
            p_sel_list.append(p_sub)
            y_sel_list.append((s11[idx_c].label_raw[vy[pick], vx[pick]] == 1).astype(np.int64))
        p_sel = np.concatenate(p_sel_list)
        y_sel = np.concatenate(y_sel_list)
        _, _, aurc_ent = risk_coverage_curve(p_sel, y_sel, np.concatenate(ent_list))
        _, _, aurc_ens = risk_coverage_curve(p_sel, y_sel, np.concatenate(ens_list))
        _, _, aurc_csz = risk_coverage_curve(p_sel, y_sel, np.concatenate(csize_list))
        e30_aurc["entropy"].append(aurc_ent)
        e30_aurc["ensemble_disagreement"].append(aurc_ens)
        e30_aurc["conformal_set_size"].append(aurc_csz)

    # External OOD datasets (calibrated on full Sen1Floods11)
    X_all, p_all, y_all = _subsample_pixels(
        s11, [c[0] for c in cache_s11], [c[2] for c in cache_s11], per_chip=150, seed=seed
    )
    q_all = split_conformal_calibrate(p_all, y_all, alpha=alpha)
    q0_all, q1_all = mondrian_conformal_calibrate(p_all, y_all, alpha=alpha)
    for ds_name, ds_s, ds_c in [("kuro_siwo", ks, cache_ks), ("urbansarfloods", usf, cache_usf)]:
        X_t, p_t, y_t = _subsample_pixels(ds_s, [c[0] for c in ds_c], [c[2] for c in ds_c], per_chip=500, seed=seed)
        c_sp, s_sp = eval_conformal_coverage(*conformal_predict_sets(p_t, q_all)[:2], y_t)
        c_mo, s_mo = eval_conformal_coverage(*conformal_predict_sets(p_t, q0_all, q1_all)[:2], y_t)
        q_wt = weighted_conformal_calibrate(X_all, p_all, y_all, X_t, alpha=alpha, seed=seed)
        c_wt, s_wt = eval_conformal_coverage(*conformal_predict_sets(p_t, q_wt)[:2], y_t)
        e28_rows.append(
            {
                "dataset": ds_name,
                "event": f"{ds_name}_OOD",
                "split_cov": round(c_sp, 4), "split_size": round(s_sp, 4),
                "mondrian_cov": round(c_mo, 4), "mondrian_size": round(s_mo, 4),
                "weighted_cov": round(c_wt, 4), "weighted_size": round(s_wt, 4),
                "aci_cov": float("nan"), "aci_size": float("nan"),
                "kshot_cov": float("nan"), "kshot_size": float("nan"),
            }
        )

    # --- E31: Active Learning Budget Simulation {1, 5, 10, 20} ---
    e31_summary: dict[str, Any] = {}
    rng_al = np.random.default_rng(seed)
    for budget in AL_BUDGETS:
        ious_unc: list[float] = []
        ious_rnd: list[float] = []
        for ev in events:
            te_idx = [i for i, s in enumerate(s11) if s.event == ev and np.any(cache_s11[i][2])]
            if len(te_idx) <= budget + 2:
                continue
            chip_ents = [float(np.mean(binary_entropy(cache_s11[i][0][cache_s11[i][2]]))) for i in te_idx]
            unc_order = [te_idx[k] for k in np.argsort(chip_ents)[::-1]]
            rnd_order = rng_al.permutation(te_idx).tolist()

            for mode, chosen_all, bucket in [("unc", unc_order, ious_unc), ("rnd", rnd_order, ious_rnd)]:
                lab_idx = chosen_all[:budget]
                eval_idx = chosen_all[budget:]
                # Calibrate optimal probability threshold on labeled budget chips
                _, p_b, y_b = _subsample_pixels(
                    [s11[i] for i in lab_idx],
                    [cache_s11[i][0] for i in lab_idx],
                    [cache_s11[i][2] for i in lab_idx],
                    per_chip=500,
                    seed=seed,
                )
                best_t, best_j = 0.5, -1.0
                for t in np.linspace(0.2, 0.8, 13):
                    pr = p_b >= t
                    tp = float(np.sum(pr & (y_b == 1)))
                    fp = float(np.sum(pr & (y_b == 0)))
                    fn = float(np.sum((~pr) & (y_b == 1)))
                    j = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
                    if j > best_j:
                        best_j, best_t = j, float(t)
                tp_s = fp_s = fn_s = 0.0
                for i in eval_idx:
                    p_e, _, v_e = cache_s11[i]
                    pr = (p_e >= best_t) & v_e
                    tr = (s11[i].label_raw == 1) & v_e
                    tp_s += float(np.count_nonzero(pr & tr))
                    fp_s += float(np.count_nonzero(pr & (~tr)))
                    fn_s += float(np.count_nonzero((~pr) & tr))
                bucket.append(tp_s / (tp_s + fp_s + fn_s) if (tp_s + fp_s + fn_s) > 0 else 0.0)

        m_u, ci_u = event_bootstrap_ci(np.asarray(ious_unc), seed=seed)
        m_r, ci_r = event_bootstrap_ci(np.asarray(ious_rnd), seed=seed)
        e31_summary[str(budget)] = {
            "n_events": len(ious_unc),
            "uncertainty_iou": round(m_u, 4),
            "uncertainty_ci": [round(ci_u[0], 4), round(ci_u[1], 4)],
            "random_iou": round(m_r, 4),
            "random_ci": [round(ci_r[0], 4), round(ci_r[1], 4)],
            "delta_iou": round(m_u - m_r, 4),
        }

    # --- Figures ---
    figures_dir.mkdir(parents=True, exist_ok=True)
    # 1. Coverage vs Event
    s11_rows = [r for r in e28_rows if r["dataset"] == "sen1floods11"]
    fig1 = figures_dir / f"m14_coverage_vs_event_{cfg_hash}.png"
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
    ev_names = [r["event"] for r in s11_rows]
    for col, lbl, colr in [
        ("split_cov", "Split Conformal", "#e53e3e"),
        ("mondrian_cov", "Mondrian", "#3182ce"),
        ("weighted_cov", "Weighted CP (Tibshirani)", "#805ad5"),
        ("aci_cov", "ACI (Gibbs & Candès)", "#38a169"),
        ("kshot_cov", "K-Shot Recal (2 chips)", "#dd6b20"),
    ]:
        ax.plot(ev_names, [r[col] for r in s11_rows], marker="o", label=lbl, color=colr)
    ax.axhline(1.0 - alpha, color="black", linestyle="--", label=f"Target 1-alpha ({1-alpha:.2f})")
    ax.set_ylabel("Empirical Coverage")
    ax.set_ylim(0.5, 1.02)
    ax.tick_params(axis="x", rotation=25)
    ax.set_title(f"Sen1Floods11 | LOEO All-Events | Conformal Methods | N={len(events)} events [cfg:{cfg_hash}]", fontsize=9)
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig1)
    plt.close(fig)

    # 2. Risk-Coverage & 3. Budget Curves
    fig2 = figures_dir / f"m14_risk_coverage_and_budget_{cfg_hash}.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    cov_g, r_ent, _ = risk_coverage_curve(p_sel, y_sel, np.concatenate(ent_list))
    _, r_ens, _ = risk_coverage_curve(p_sel, y_sel, np.concatenate(ens_list))
    _, r_csz, _ = risk_coverage_curve(p_sel, y_sel, np.concatenate(csize_list))
    ax1.plot(cov_g, r_ent, label=f"Entropy (AURC={np.mean(e30_aurc['entropy']):.3f})")
    ax1.plot(cov_g, r_ens, label=f"Ensemble (AURC={np.mean(e30_aurc['ensemble_disagreement']):.3f})")
    ax1.plot(cov_g, r_csz, label=f"Set Size (AURC={np.mean(e30_aurc['conformal_set_size']):.3f})")
    ax1.set_xlabel("Coverage")
    ax1.set_ylabel("Selective Risk (Error Rate)")
    ax1.set_title(f"Sen1Floods11 | LOEO | Selective Prediction | N={len(events)} [cfg:{cfg_hash}]", fontsize=8)
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.25)

    bs = [int(b) for b in AL_BUDGETS]
    ax2.plot(bs, [e31_summary[str(b)]["uncertainty_iou"] for b in bs], marker="o", label="Uncertainty Sampling")
    ax2.plot(bs, [e31_summary[str(b)]["random_iou"] for b in bs], marker="s", label="Random Sampling")
    ax2.set_xlabel("Labeled Chips Budget (K)")
    ax2.set_ylabel("Target-Event IoU")
    ax2.set_title(f"Sen1Floods11 | LOEO | Active Learning Budget | N={len(events)} [cfg:{cfg_hash}]", fontsize=8)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig2)
    plt.close(fig)

    # Aggregate E28 & E29
    e28_agg = {}
    for key in ("split", "mondrian", "weighted", "aci", "kshot"):
        cov_m, cov_ci = event_bootstrap_ci(np.array([r[f"{key}_cov"] for r in s11_rows]), seed=seed)
        sz_m, _ = event_bootstrap_ci(np.array([r[f"{key}_size"] for r in s11_rows]), seed=seed)
        e28_agg[key] = {"mean_cov": round(cov_m, 4), "cov_ci": [round(cov_ci[0], 4), round(cov_ci[1], 4)], "mean_set_size": round(sz_m, 4)}

    viol_rate = float(np.mean([r["violated"] for r in e29_rows]))
    summary = {
        "config_hash": cfg_hash,
        "alpha": alpha,
        "e28_sen1floods11_agg": e28_agg,
        "e28_per_event_and_ood": e28_rows,
        "e29_crc_recall": {
            "target_recall": 1.0 - alpha,
            "mean_crc_recall": round(float(np.mean([r["crc_recall"] for r in e29_rows])), 4),
            "violation_rate": round(viol_rate, 4),
            "per_event": e29_rows,
        },
        "e30_aurc_mean": {k: round(float(np.mean(v)), 4) for k, v in e30_aurc.items()},
        "e31_active_learning": e31_summary,
        "figures": [str(fig1), str(fig2)],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "m14_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
