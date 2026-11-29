"""Leave-One-Event-Out (LOEO) tuning and evaluation harness with leakage guard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from echo_sar_analysis.validation.metrics import compute_scene_metrics
from echo_sar_core.detect.detectors import DetectorConfig, DetectorMethod, build_detector
from echo_sar_core.detect.postprocess import postprocess_flood_mask
from echo_sar_core.errors import MissingTerrainLayerError
from echo_sar_core.masks import compute_hand_mask, compute_slope_mask
from echo_sar_core.speckle import apply_speckle_filter, db_to_linear, linear_to_db

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class EventSample:
    """In-memory representation of an event's SAR + label arrays for LOEO."""

    event: str
    vv_db: FloatArray
    vh_db: FloatArray
    label_raw: NDArray[np.int_]
    pre_vv_db: FloatArray | None = None
    pre_vh_db: FloatArray | None = None
    dem: FloatArray | None = None
    jrc_water: NDArray[np.int_] | None = None
    chip_id: str | None = None


def evaluate_config_on_sample(
    sample: EventSample,
    cfg: DetectorConfig,
    *,
    speckle_filter: str = "none",
    window_size: int = 5,
    hand_mask: BoolArray | None = None,
    require_terrain_layers: bool = False,
) -> tuple[BoolArray, dict[str, float]]:
    """Run speckle filter + detector + postprocess on one EventSample and score it."""
    if require_terrain_layers and (sample.dem is None or sample.jrc_water is None):
        raise MissingTerrainLayerError(
            f"Missing required terrain layers (dem/jrc_water) for event '{sample.event}'",
            "Cache CopernicusDEM.tif and JRCWaterHand.tif before running terrain-masked evaluation.",
        )
    valid = (sample.label_raw != -1) & np.isfinite(sample.vv_db) & np.isfinite(sample.vh_db)

    if speckle_filter != "none":
        vh_lin = db_to_linear(np.nan_to_num(sample.vh_db, nan=-35.0).astype(np.float32))
        vh_filt = apply_speckle_filter(
            vh_lin,
            method=speckle_filter,  # type: ignore[arg-type]
            window_size=window_size,
        )
        vh_in = linear_to_db(vh_filt)
    else:
        vh_in = sample.vh_db

    det = build_detector(cfg)
    out = det.detect(
        sample.vv_db,
        vh_in,
        valid,
        pre_vv_db=sample.pre_vv_db,
        pre_vh_db=sample.pre_vh_db,
    )
    effective_hand_mask = hand_mask
    if require_terrain_layers and effective_hand_mask is None:
        assert sample.dem is not None and sample.jrc_water is not None
        slope_excl = compute_slope_mask(sample.dem, pixel_size_m=10.0, max_slope_deg=15.0).mask
        hand_keep = compute_hand_mask(sample.dem, max_hand_m=15.0).mask
        jrc_perm = sample.jrc_water == 1
        effective_hand_mask = hand_keep & (~slope_excl) & (~jrc_perm)

    clean_mask, _ = postprocess_flood_mask(
        out.mask,
        morph_kernel_size=cfg.morph_kernel_size,
        min_mapping_unit_px=cfg.min_mapping_unit_px,
        fill_holes=cfg.fill_holes,
        hand_mask=effective_hand_mask,
    )
    metrics = compute_scene_metrics(clean_mask, sample.label_raw)
    return clean_mask, metrics


def run_loeo_tune_and_eval(
    samples: list[EventSample],
    held_out_event: str,
    *,
    candidate_methods: tuple[DetectorMethod, ...] = (
        "static_db",
        "otsu",
        "kittler_illingworth",
        "hsba",
        "dist_fit",
        "gmm_mrf",
    ),
    candidate_vh_thresholds: tuple[float, ...] = (-22.0, -20.5, -19.0, -17.5),
    candidate_filters: tuple[str, ...] = ("none", "refined_lee", "gamma_map"),
    seen_tuning_events: set[str] | None = None,
) -> dict[str, Any]:
    """Tune strictly on train_samples (excluding held_out_event), then evaluate on held_out_event.

    If ``seen_tuning_events`` is provided, records every event touched during tuning so
    tests can assert zero test-set leakage.
    """
    train_samples = [s for s in samples if s.event != held_out_event]
    test_samples = [s for s in samples if s.event == held_out_event]
    if not train_samples or not test_samples:
        raise ValueError(f"Need both train and held_out={held_out_event} samples.")

    if seen_tuning_events is not None:
        for s in train_samples:
            seen_tuning_events.add(s.event)
        if held_out_event in seen_tuning_events:
            raise AssertionError(f"Test leakage detected: {held_out_event} in tuning set!")

    best_score = -1.0
    best_cfg: DetectorConfig | None = None
    best_filter = "none"

    for method in candidate_methods:
        thresh_grid = candidate_vh_thresholds if method == "static_db" else (-20.5,)
        for thresh in thresh_grid:
            for filt in candidate_filters:
                cfg = DetectorConfig(method=method, vh_thresh_db=thresh)
                ious = [
                    evaluate_config_on_sample(s, cfg, speckle_filter=filt)[1]["iou"]
                    for s in train_samples
                ]
                mean_iou = float(np.mean(ious))
                if mean_iou > best_score:
                    best_score = mean_iou
                    best_cfg = cfg
                    best_filter = filt

    assert best_cfg is not None
    test_metrics = [
        evaluate_config_on_sample(s, best_cfg, speckle_filter=best_filter)[1] for s in test_samples
    ]
    return {
        "held_out_event": held_out_event,
        "train_events": [s.event for s in train_samples],
        "tuned_method": best_cfg.method,
        "tuned_vh_thresh_db": best_cfg.vh_thresh_db,
        "tuned_filter": best_filter,
        "train_mean_iou": round(best_score, 6),
        "test_metrics": test_metrics[0],
    }
