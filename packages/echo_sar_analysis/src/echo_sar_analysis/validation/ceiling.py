"""M10 Part E: Label-noise ceiling estimation via boundary sweeps, dilation/erosion oracle, and hand-vs-weak agreement."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import binary_dilation, binary_erosion

from echo_sar_analysis.validation.metrics import compute_boundary_f1, compute_confusion_counts

BoolArray = NDArray[np.bool_]


def label_dilation_erosion_oracle(
    labels: list[NDArray[np.int_]],
    *,
    radii: tuple[int, ...] = (1, 2),
    ignore_value: int = -1,
) -> dict[str, float]:
    """Upper-bound IoU achievable under +-r pixel boundary annotation jitter."""
    out: dict[str, float] = {}
    for r in radii:
        struct = np.ones((2 * r + 1, 2 * r + 1), dtype=bool)
        tp_d = fp_d = fn_d = 0.0
        tp_e = fp_e = fn_e = 0.0
        for lbl in labels:
            valid = lbl != ignore_value
            truth = (lbl == 1) & valid
            if not np.any(truth):
                continue
            dil = binary_dilation(truth, structure=struct) & valid
            ero = binary_erosion(truth, structure=struct) & valid
            c_d = compute_confusion_counts(dil, lbl, ignore_value=ignore_value)
            c_e = compute_confusion_counts(ero, lbl, ignore_value=ignore_value)
            tp_d += c_d["tp"]
            fp_d += c_d["fp"]
            fn_d += c_d["fn"]
            tp_e += c_e["tp"]
            fp_e += c_e["fp"]
            fn_e += c_e["fn"]
        iou_dil = tp_d / (tp_d + fp_d + fn_d) if (tp_d + fp_d + fn_d) > 0 else 1.0
        iou_ero = tp_e / (tp_e + fp_e + fn_e) if (tp_e + fp_e + fn_e) > 0 else 1.0
        out[f"dilate_{r}px_iou"] = round(iou_dil, 6)
        out[f"erode_{r}px_iou"] = round(iou_ero, 6)
        out[f"mean_jitter_{r}px_iou"] = round(0.5 * (iou_dil + iou_ero), 6)
    return out


def boundary_tolerance_oracle_sweep(
    pred_masks: list[BoolArray],
    labels: list[NDArray[np.int_]],
    *,
    tolerances: tuple[int, ...] = (0, 1, 2, 3, 5),
    ignore_value: int = -1,
) -> dict[str, float]:
    """Sweep boundary tolerance (0..5 px) for Boundary F1 and relaxed-boundary IoU."""
    out: dict[str, float] = {}
    for tol in tolerances:
        bf1_vals: list[float] = []
        tp_sum = fp_sum = fn_sum = 0.0
        struct = np.ones((2 * tol + 1, 2 * tol + 1), dtype=bool)
        for pred, lbl in zip(pred_masks, labels, strict=True):
            valid = lbl != ignore_value
            truth = (lbl == 1) & valid
            if not np.any(truth):
                continue
            bf1_vals.append(compute_boundary_f1(pred, truth, valid, tolerance_px=tol))
            if tol == 0:
                p_rel = pred & valid
                t_rel = truth
            else:
                t_dil = binary_dilation(truth, structure=struct) & valid
                p_dil = binary_dilation(pred & valid, structure=struct) & valid
                # Predictions within tol of truth count as TP; truth within tol of pred count as covered
                tp_sum += float(np.count_nonzero((pred & valid) & t_dil))
                fp_sum += float(np.count_nonzero((pred & valid) & (~t_dil)))
                fn_sum += float(np.count_nonzero(truth & (~p_dil)))
                continue
            c = compute_confusion_counts(p_rel, lbl, ignore_value=ignore_value)
            tp_sum += c["tp"]
            fp_sum += c["fp"]
            fn_sum += c["fn"]

        out[f"boundary_f1_{tol}px"] = round(float(np.mean(bf1_vals)), 6) if bf1_vals else float("nan")
        iou_rel = tp_sum / (tp_sum + fp_sum + fn_sum) if (tp_sum + fp_sum + fn_sum) > 0 else 1.0
        out[f"relaxed_iou_{tol}px"] = round(iou_rel, 6)
    return out


def hand_vs_weak_agreement(
    hand_labels: list[NDArray[np.int_]],
    weak_labels: list[NDArray[np.int_]],
    *,
    ignore_value: int = -1,
) -> dict[str, float]:
    """Compute pooled IoU and F1 between hand-made labels and weak/derived labels."""
    tp = fp = fn = tn = 0.0
    for h_lbl, w_lbl in zip(hand_labels, weak_labels, strict=True):
        valid = (h_lbl != ignore_value) & (w_lbl != ignore_value)
        h_pos = (h_lbl == 1) & valid
        w_pos = (w_lbl == 1) & valid
        tp += float(np.count_nonzero(h_pos & w_pos))
        fp += float(np.count_nonzero((~h_pos) & w_pos))
        fn += float(np.count_nonzero(h_pos & (~w_pos)))
        tn += float(np.count_nonzero((~h_pos) & (~w_pos)))
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 1.0
    return {
        "hand_vs_weak_iou": round(iou, 6),
        "hand_vs_weak_f1": round(f1, 6),
        "n_pairs": float(len(hand_labels)),
    }
