"""Segmentation, boundary, area, and distance-aware flood evaluation metrics."""

from __future__ import annotations

from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt

BoolArray = NDArray[np.bool_]


def _extract_boundary(mask: BoolArray) -> BoolArray:
    if not np.any(mask):
        return np.zeros_like(mask, dtype=bool)
    eroded = binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)
    return cast(BoolArray, (mask & (~eroded)).astype(np.bool_))


def compute_boundary_f1(
    pred: BoolArray,
    truth: BoolArray,
    valid: BoolArray,
    *,
    tolerance_px: int = 2,
) -> float:
    """Compute boundary F1-score within a morphological tolerance (pixels)."""
    p_b = _extract_boundary(pred & valid)
    t_b = _extract_boundary(truth & valid)
    n_p = int(np.count_nonzero(p_b))
    n_t = int(np.count_nonzero(t_b))
    if n_p == 0 and n_t == 0:
        return 1.0
    if n_p == 0 or n_t == 0:
        return 0.0

    struct = np.ones((2 * tolerance_px + 1, 2 * tolerance_px + 1), dtype=bool)
    p_dil = binary_dilation(p_b, structure=struct)
    t_dil = binary_dilation(t_b, structure=struct)

    prec = float(np.count_nonzero(p_b & t_dil)) / float(n_p)
    rec = float(np.count_nonzero(t_b & p_dil)) / float(n_t)
    if prec + rec <= 0.0:
        return 0.0
    return (2.0 * prec * rec) / (prec + rec)


def compute_mean_boundary_distance(
    pred: BoolArray,
    truth: BoolArray,
    valid: BoolArray,
) -> float:
    """Compute symmetric mean Euclidean distance (pixels) between predicted & truth boundaries."""
    p_b = _extract_boundary(pred & valid)
    t_b = _extract_boundary(truth & valid)
    if not np.any(p_b) and not np.any(t_b):
        return 0.0
    if not np.any(p_b) or not np.any(t_b):
        return float(max(pred.shape))

    edt_t = distance_transform_edt(~t_b)
    edt_p = distance_transform_edt(~p_b)
    d_p2t = float(np.mean(edt_t[p_b]))
    d_t2p = float(np.mean(edt_p[t_b]))
    return 0.5 * (d_p2t + d_t2p)


def compute_scene_metrics(
    pred: BoolArray,
    label_raw: NDArray[np.int_],
    *,
    ignore_value: int = -1,
    boundary_tolerance_px: int = 2,
) -> dict[str, float]:
    """Compute all M5 pixel, boundary, area, and distance-aware metrics for one scene.

    Pixels where ``label_raw == ignore_value`` are excluded from all counts.
    """
    valid = label_raw != ignore_value
    truth = label_raw == 1

    p = pred & valid
    t = truth & valid

    tp = float(np.count_nonzero(valid & p & t))
    fp = float(np.count_nonzero(valid & p & (~t)))
    fn = float(np.count_nonzero(valid & (~p) & t))
    tn = float(np.count_nonzero(valid & (~p) & (~t)))
    total = tp + fp + fn + tn

    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
    overall_acc = (tp + tn) / total if total > 0 else 1.0

    # Cohen's kappa
    if total > 0:
        p_yes_pred = (tp + fp) / total
        p_yes_true = (tp + fn) / total
        p_no_pred = (tn + fn) / total
        p_no_true = (tn + fp) / total
        pe = p_yes_pred * p_yes_true + p_no_pred * p_no_true
        kappa = (overall_acc - pe) / (1.0 - pe) if (1.0 - pe) > 1e-12 else 0.0
    else:
        kappa = 1.0

    omission = 1.0 - recall
    commission = 1.0 - precision
    pred_pos = tp + fp
    true_pos = tp + fn
    if true_pos > 0:
        area_err_pct = ((pred_pos - true_pos) / true_pos) * 100.0
    else:
        area_err_pct = 0.0 if pred_pos == 0 else 100.0

    bf1 = compute_boundary_f1(pred, truth, valid, tolerance_px=boundary_tolerance_px)
    bdist = compute_mean_boundary_distance(pred, truth, valid)

    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "iou": round(iou, 6),
        "kappa": round(kappa, 6),
        "overall_accuracy": round(overall_acc, 6),
        "omission_error": round(omission, 6),
        "commission_error": round(commission, 6),
        "boundary_f1": round(bf1, 6),
        "flooded_area_error_pct": round(area_err_pct, 4),
        "mean_boundary_distance_px": round(bdist, 4),
        "n_valid_px": float(total),
    }
