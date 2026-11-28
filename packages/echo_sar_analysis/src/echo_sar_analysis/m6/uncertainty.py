"""Uncertainty calibration (ECE, reliability), split-conformal prediction, and detector ensemble."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from echo_sar_core.detect.detectors import DetectorConfig, DetectorMethod, build_detector

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]


def compute_ece_and_reliability(
    probs: FloatArray,
    labels_raw: NDArray[np.int_],
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE), Brier score, and reliability bin stats."""
    valid = (labels_raw != -1) & np.isfinite(probs)
    p = np.clip(probs[valid].astype(np.float64), 0.0, 1.0)
    y = (labels_raw[valid] == 1).astype(np.float64)
    if p.size == 0:
        return {"ece": 0.0, "brier": 0.0, "bins": []}

    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info: list[dict[str, float]] = []
    n_total = float(p.size)

    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(np.count_nonzero(mask))
        if cnt == 0:
            continue
        conf_m = float(np.mean(p[mask]))
        acc_m = float(np.mean(y[mask]))
        ece += (cnt / n_total) * abs(acc_m - conf_m)
        bins_info.append(
            {
                "bin_mid": round(0.5 * (lo + hi), 3),
                "mean_conf": round(conf_m, 4),
                "empirical_freq": round(acc_m, 4),
                "count": float(cnt),
            }
        )

    return {"ece": round(ece, 5), "brier": round(brier, 5), "bins": bins_info}


def split_conformal_calibrate(
    cal_probs: FloatArray,
    cal_labels_raw: NDArray[np.int_],
    *,
    alpha: float = 0.10,
) -> float:
    """Calibrate split-conformal nonconformity quantile q_hat for target coverage 1 - alpha.

    Nonconformity score: s(x, y) = 1 - p(y | x), where p(1|x)=prob, p(0|x)=1-prob.
    """
    valid = (cal_labels_raw != -1) & np.isfinite(cal_probs)
    p = np.clip(cal_probs[valid].astype(np.float64), 0.0, 1.0)
    y = (cal_labels_raw[valid] == 1).astype(np.int64)
    n = p.size
    if n < 10:
        return 1.0 - alpha

    scores = np.where(y == 1, 1.0 - p, p)
    level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    return float(np.quantile(scores, level, method="higher"))


def evaluate_conformal_sets(
    probs: FloatArray,
    labels_raw: NDArray[np.int_],
    q_hat: float,
) -> dict[str, Any]:
    """Evaluate split-conformal prediction sets: empirical coverage and ambiguous/excess area."""
    valid = (labels_raw != -1) & np.isfinite(probs)
    p = np.clip(probs[valid].astype(np.float64), 0.0, 1.0)
    y = (labels_raw[valid] == 1).astype(np.int64)

    include_water = (1.0 - p) <= q_hat
    include_land = p <= q_hat
    covered = np.where(y == 1, include_water, include_land)
    ambiguous = include_water & include_land

    emp_cov = float(np.mean(covered)) if p.size else 0.0
    ambig_pct = float(np.mean(ambiguous)) * 100.0 if p.size else 0.0

    # Excess predicted flood area of upper conformal mask (include_water) vs point mask (p>=0.5)
    point_area = max(int(np.count_nonzero(p >= 0.5)), 1)
    upper_area = int(np.count_nonzero(include_water))
    excess_pct = ((upper_area - point_area) / point_area) * 100.0

    return {
        "q_hat": round(q_hat, 5),
        "empirical_coverage": round(emp_cov, 4),
        "ambiguous_px_pct": round(ambig_pct, 2),
        "upper_excess_area_pct": round(excess_pct, 2),
        "upper_mask_2d": ((1.0 - probs) <= q_hat) & (labels_raw != -1),
        "ambiguous_mask_2d": (((1.0 - probs) <= q_hat) & (probs <= q_hat)) & (labels_raw != -1),
    }


def ensemble_detector_agreement(
    vv_db: FloatArray,
    vh_db: FloatArray,
    labels_raw: NDArray[np.int_],
    *,
    methods: tuple[DetectorMethod, ...] = ("otsu", "kittler_illingworth", "hsba", "gmm_mrf"),
) -> dict[str, Any]:
    """Compute pixel-wise agreement across detectors and test if it predicts correctness."""
    valid = (labels_raw != -1) & np.isfinite(vv_db) & np.isfinite(vh_db)
    truth = labels_raw == 1

    votes = np.zeros_like(vh_db, dtype=np.float32)
    for m in methods:
        out = build_detector(DetectorConfig(method=m)).detect(vv_db, vh_db, valid)
        votes += out.mask.astype(np.float32)

    agreement = votes / float(len(methods))  # in [0, 1]
    consensus_pred = agreement >= 0.5
    correct = consensus_pred == truth

    # Compare accuracy when detectors unanimously agree (0.0 or 1.0) vs split (0.25..0.75)
    unanimous = valid & ((agreement == 0.0) | (agreement == 1.0))
    split = valid & (~unanimous)
    acc_unanimous = float(np.mean(correct[unanimous])) if np.any(unanimous) else 0.0
    acc_split = float(np.mean(correct[split])) if np.any(split) else 0.0

    return {
        "agreement_map": agreement,
        "unanimous_fraction": round(float(np.mean(unanimous[valid])), 4) if np.any(valid) else 0.0,
        "accuracy_when_unanimous": round(acc_unanimous, 4),
        "accuracy_when_split": round(acc_split, 4),
        "agreement_predicts_correctness": acc_unanimous > acc_split,
    }
