"""Error analysis: stratified FP/FN breakdown and top-k worst-chip error atlases."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BoolArray = NDArray[np.bool_]
FloatArray = NDArray[np.float32]


def stratify_fp_fn(
    pred: BoolArray,
    label_raw: NDArray[np.int_],
    *,
    vh_db: FloatArray | None = None,
    slope_deg: FloatArray | None = None,
    hand_m: FloatArray | None = None,
    incidence_deg: FloatArray | None = None,
    permanent_water: BoolArray | None = None,
) -> dict[str, dict[str, int]]:
    """Classify FP and FN pixel counts across auxiliary strata."""
    valid = label_raw != -1
    truth = label_raw == 1
    fp = valid & pred & (~truth)
    fn = valid & (~pred) & truth

    strata: dict[str, dict[str, int]] = {
        "overall": {"fp_px": int(np.count_nonzero(fp)), "fn_px": int(np.count_nonzero(fn))}
    }

    if vh_db is not None:
        # Backscatter proxy regimes: dark_smooth (<-22 dB), mid (-22..-15), bright_veg_urban (>-15)
        for name, cond in (
            ("vh_lt_m22", vh_db < -22.0),
            ("vh_m22_to_m15", (vh_db >= -22.0) & (vh_db <= -15.0)),
            ("vh_gt_m15", vh_db > -15.0),
        ):
            strata[name] = {
                "fp_px": int(np.count_nonzero(fp & cond)),
                "fn_px": int(np.count_nonzero(fn & cond)),
            }

    if slope_deg is not None:
        strata["steep_slope_gt5deg"] = {
            "fp_px": int(np.count_nonzero(fp & (slope_deg > 5.0))),
            "fn_px": int(np.count_nonzero(fn & (slope_deg > 5.0))),
        }

    if hand_m is not None:
        strata["high_hand_gt15m"] = {
            "fp_px": int(np.count_nonzero(fp & (hand_m > 15.0))),
            "fn_px": int(np.count_nonzero(fn & (hand_m > 15.0))),
        }

    if incidence_deg is not None:
        strata["steep_inc_lt35deg"] = {
            "fp_px": int(np.count_nonzero(fp & (incidence_deg < 35.0))),
            "fn_px": int(np.count_nonzero(fn & (incidence_deg < 35.0))),
        }

    if permanent_water is not None:
        dist = distance_transform_edt(~permanent_water)
        strata["near_perm_water_le5px"] = {
            "fp_px": int(np.count_nonzero(fp & (dist <= 5.0))),
            "fn_px": int(np.count_nonzero(fn & (dist <= 5.0))),
        }

    return strata


def render_error_atlas(
    worst_cases: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Render top-k worst chips with Post VH, Ground Truth, Prediction, and TP/FP/FN overlay."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    k = len(worst_cases)
    if k == 0:
        raise ValueError("worst_cases must be non-empty")

    fig, axes = plt.subplots(k, 4, figsize=(13, 3.3 * k))
    axes_2d = np.atleast_2d(axes)

    for row_idx, case in enumerate(worst_cases):
        vh = case["vh_db"]
        lbl = case["label_raw"]
        pred = case["pred"]
        valid = lbl != -1
        truth = lbl == 1

        # RGB overlay: TP=green, FP=red, FN=blue, ignored=gray
        rgb = np.zeros((*pred.shape, 3), dtype=np.float32)
        rgb[valid & pred & truth] = [0.1, 0.8, 0.2]
        rgb[valid & pred & (~truth)] = [0.95, 0.15, 0.15]
        rgb[valid & (~pred) & truth] = [0.15, 0.35, 0.95]
        rgb[~valid] = [0.5, 0.5, 0.5]

        axes_2d[row_idx, 0].imshow(vh, cmap="gray", vmin=-30, vmax=0)
        axes_2d[row_idx, 0].set_title(f"{case['event']} ({case['method']})\nVH (dB)")
        axes_2d[row_idx, 1].imshow(np.where(valid, truth, 0.5), cmap="Blues", vmin=0, vmax=1)
        axes_2d[row_idx, 1].set_title("Ground Truth")
        axes_2d[row_idx, 2].imshow(pred, cmap="Blues", vmin=0, vmax=1)
        axes_2d[row_idx, 2].set_title(f"Prediction (IoU={case['iou']:.3f})")
        axes_2d[row_idx, 3].imshow(rgb)
        axes_2d[row_idx, 3].set_title("TP=Green | FP=Red | FN=Blue")

        for col in range(4):
            axes_2d[row_idx, col].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path
