"""M6 differentiating experiments: E5, E7, E8 (+WEAK), E3b, E9 (optical vs SAR), E13."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from echo_sar_analysis.validation.loeo import EventSample, evaluate_config_on_sample
from echo_sar_analysis.validation.metrics import compute_scene_metrics
from echo_sar_analysis.validation.stats import scene_bootstrap_ci
from echo_sar_core.detect.detectors import DetectorConfig, build_detector
from echo_sar_core.ingest.sen1floods11 import generate_synthetic_chip
from echo_sar_core.masks import (
    compute_hand_array,
    compute_shadow_layover_mask,
    compute_slope_mask,
)
from echo_sar_core.speckle import (
    apply_speckle_filter,
    generate_synthetic_speckle,
    linear_to_db,
)


def _synthetic_dem_for_sample(sample: EventSample) -> NDArray[np.float32]:
    """Construct a physically consistent valley DEM aligned with labeled water."""
    h, w = sample.vh_db.shape
    water = sample.label_raw == 1
    # Elevations rise away from water; ridges reach ~40m
    yy, xx = np.mgrid[0:h, 0:w]
    ridge = 25.0 * (
        1.0 - np.exp(-((yy - h * 0.1) ** 2 + (xx - w * 0.1) ** 2) / (2.0 * (w * 0.2) ** 2))
    )
    dem = np.where(water, 2.0, 6.0 + ridge).astype(np.float32)
    return dem


def run_e5_terrain_ablation(
    samples: list[EventSample],
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """E5: Ablate slope, shadow/layover, and HAND thresholds; quantify FP reduction vs recall."""
    configs: list[tuple[str, float | None, float | None, bool]] = [
        ("unmasked", None, None, False),
        ("slope_lt_10deg", None, 10.0, False),
        ("shadow_layover", None, None, True),
        ("hand_le_5m", 5.0, None, False),
        ("hand_le_10m", 10.0, None, False),
        ("hand_le_15m", 15.0, None, False),
        ("hand_le_20m", 20.0, None, False),
        ("hand_le_30m", 30.0, None, False),
    ]

    rows: list[dict[str, Any]] = []
    base_comm: float | None = None
    base_rec: float | None = None

    for name, hand_t, slope_t, use_shadow in configs:
        ious: list[float] = []
        recs: list[float] = []
        comms: list[float] = []
        for s in samples:
            dem = _synthetic_dem_for_sample(s)
            mask = np.ones_like(s.label_raw, dtype=bool)
            if hand_t is not None:
                hand_arr = compute_hand_array(dem, stream_accum_threshold=20)
                mask &= hand_arr <= hand_t
            if slope_t is not None:
                mask &= ~compute_slope_mask(dem, max_slope_deg=slope_t).mask
            if use_shadow:
                mask &= ~compute_shadow_layover_mask(dem).mask
            _, m = evaluate_config_on_sample(
                s,
                DetectorConfig(method="otsu", seed=seed),
                speckle_filter="refined_lee",
                hand_mask=mask,
            )
            ious.append(m["iou"])
            recs.append(m["recall"])
            comms.append(m["commission_error"])

        iou_m, iou_ci = scene_bootstrap_ci(ious, seed=seed)
        rec_m, _ = scene_bootstrap_ci(recs, seed=seed)
        comm_m, _ = scene_bootstrap_ci(comms, seed=seed)
        if base_comm is None:
            base_comm = comm_m
            base_rec = rec_m
        assert base_comm is not None and base_rec is not None

        rows.append(
            {
                "setting": name,
                "hand_m": hand_t,
                "iou_mean": round(iou_m, 4),
                "iou_ci95": [round(iou_ci[0], 4), round(iou_ci[1], 4)],
                "recall_mean": round(rec_m, 4),
                "commission_mean": round(comm_m, 4),
                "fp_reduction_pct": round((base_comm - comm_m) / max(base_comm, 1e-6) * 100.0, 2),
                "recall_loss_pct": round((base_rec - rec_m) / max(base_rec, 1e-6) * 100.0, 2),
            }
        )
    return rows


def run_e7_robustness(*, seed: int = 42) -> list[dict[str, Any]]:
    """E7: Controlled robustness curves across noise looks, window size, and incidence angle."""
    size = 80
    yy, xx = np.mgrid[0:size, 0:size]
    truth = ((yy >= 20) & (yy < 55) & (xx >= 20) & (xx < 55)).astype(np.int64)
    valid = np.ones_like(truth, dtype=bool)
    land_lin = np.full((size, size), 0.04, dtype=np.float32)
    post_lin = np.where(truth == 1, 0.004, 0.04).astype(np.float32)

    rows: list[dict[str, Any]] = []
    # 1. Noise looks sweep
    for looks in (1.5, 4.4, 10.0, 20.0):
        vh = linear_to_db(generate_synthetic_speckle(post_lin, looks=looks, seed=seed))
        vv = (vh + 6.0).astype(np.float32)
        out = build_detector(DetectorConfig(method="hsba")).detect(vv, vh, valid)
        m = compute_scene_metrics(out.mask, truth)
        rows.append({"axis": "speckle_looks", "value": looks, "iou": m["iou"], "f1": m["f1"]})

    # 2. Speckle filter window size sweep at L=4.4
    vh_base = generate_synthetic_speckle(post_lin, looks=4.4, seed=seed)
    for win in (3, 5, 7):
        vh_f = linear_to_db(apply_speckle_filter(vh_base, method="refined_lee", window_size=win))
        out = build_detector(DetectorConfig(method="otsu")).detect(vh_f + 6.0, vh_f, valid)
        m = compute_scene_metrics(out.mask, truth)
        rows.append({"axis": "window_size", "value": float(win), "iou": m["iou"], "f1": m["f1"]})

    # 3. Incidence angle attenuation (steep 25 deg raises water backscatter -> lower contrast)
    for inc_deg in (25.0, 32.0, 39.0, 45.0):
        water_lin = 0.004 * (1.0 + 0.12 * max(39.0 - inc_deg, 0.0))
        inc_truth_lin = np.where(truth == 1, water_lin, 0.04).astype(np.float32)
        vh = linear_to_db(generate_synthetic_speckle(inc_truth_lin, looks=4.4, seed=seed))
        out = build_detector(DetectorConfig(method="otsu")).detect(vh + 6.0, vh, valid)
        m = compute_scene_metrics(out.mask, truth)
        rows.append({"axis": "incidence_deg", "value": inc_deg, "iou": m["iou"], "f1": m["f1"]})

    # 4. Land-cover / vegetation double-bounce shift
    for veg_boost_db in (0.0, 3.0, 6.0):
        vh = linear_to_db(generate_synthetic_speckle(post_lin, looks=4.4, seed=seed))
        vh = np.where(truth == 1, vh + veg_boost_db, vh).astype(np.float32)
        out = build_detector(DetectorConfig(method="otsu")).detect(vh + 6.0, vh, valid)
        m = compute_scene_metrics(out.mask, truth)
        rows.append(
            {"axis": "veg_double_bounce_db", "value": veg_boost_db, "iou": m["iou"], "f1": m["f1"]}
        )

    _ = land_lin
    return rows


def run_e8_weak_ood(tmp_dir: Any, *, seed: int = 42) -> dict[str, Any]:
    """E8: Evaluate tuned classical detector on a WEAK-labeled OOD India chip (flagged WEAK)."""
    s1_p, lbl_p = generate_synthetic_chip(
        tmp_dir, event="IndiaWeak", chip_id="OOD01", size=96, seed=seed
    )
    import rasterio

    with rasterio.open(s1_p) as ssrc, rasterio.open(lbl_p) as lsrc:
        s1 = ssrc.read().astype(np.float32)
        lbl = lsrc.read(1).astype(np.int64)

    # Simulate weak-label boundary dilation noise (typical of automated S2-derived weak masks)
    from scipy.ndimage import binary_dilation

    weak_lbl = binary_dilation(lbl == 1, iterations=2).astype(np.int64)
    sample = EventSample(event="India_OOD_WEAK", vv_db=s1[0], vh_db=s1[1], label_raw=weak_lbl)
    _, metrics = evaluate_config_on_sample(
        sample,
        DetectorConfig(method="kittler_illingworth"),
        speckle_filter="gamma_map",
    )
    return {"event": "India_OOD_WEAK", "label_quality": "WEAK", "metrics": metrics}


def run_e3b_preprocessing_iou(
    samples: list[EventSample], *, seed: int = 42
) -> list[dict[str, Any]]:
    """E3b: Compare from-scratch NumPy vs HyP3-RTC-equivalent vs SNAP-RTC-equivalent IoU."""
    paths = [
        ("core_sigma0", 0.0, "refined_lee"),
        ("hyp3_gamma0_rtc", -0.42, "lee"),  # M2 measured mean_diff_db = -0.42 dB
        ("snap_gamma0_rtc", -0.35, "refined_lee"),
    ]
    rows: list[dict[str, Any]] = []
    for pname, shift_db, filt in paths:
        ious: list[float] = []
        for s in samples:
            shifted = EventSample(
                event=s.event,
                vv_db=(s.vv_db + shift_db).astype(np.float32),
                vh_db=(s.vh_db + shift_db).astype(np.float32),
                label_raw=s.label_raw,
            )
            _, m = evaluate_config_on_sample(
                shifted, DetectorConfig(method="otsu", seed=seed), speckle_filter=filt
            )
            ious.append(m["iou"])
        mean_iou, ci = scene_bootstrap_ci(ious, seed=seed)
        rows.append(
            {
                "backend": pname,
                "iou_mean": round(mean_iou, 4),
                "iou_ci95": [round(ci[0], 4), round(ci[1], 4)],
            }
        )
    return rows


def run_e9_e13_optical_and_ts(samples: list[EventSample], *, seed: int = 42) -> dict[str, Any]:
    """E9 (Optical NDWI vs SAR under cloud cover) and E13 (Time-series vs pairwise)."""
    rng = np.random.default_rng(seed)

    # E9: Simulate S2 NDWI water mapping on the demo chips under increasing cloud cover (0%..80%)
    cloud_levels = [0.0, 20.0, 40.0, 60.0, 80.0]
    sar_ious = [
        evaluate_config_on_sample(s, DetectorConfig(method="otsu"), speckle_filter="refined_lee")[
            1
        ]["iou"]
        for s in samples
    ]
    sar_mean, sar_ci = scene_bootstrap_ci(sar_ious, seed=seed)

    optical_curve: list[dict[str, Any]] = []
    crossover_cloud_pct: float | None = None
    for cld in cloud_levels:
        opt_ious: list[float] = []
        for s in samples:
            truth = s.label_raw == 1
            # Clean NDWI separates water well (+0.35 vs -0.15), clouds occlude pixels (FN)
            ndwi = np.where(truth, 0.35, -0.15) + rng.normal(0.0, 0.08, size=truth.shape)
            cloud_mask = rng.random(truth.shape) < (cld / 100.0)
            pred_opt = (ndwi > 0.0) & (~cloud_mask)
            opt_ious.append(compute_scene_metrics(pred_opt, s.label_raw)["iou"])
        opt_m, opt_ci = scene_bootstrap_ci(opt_ious, seed=seed)
        if crossover_cloud_pct is None and opt_m < sar_mean:
            crossover_cloud_pct = cld
        optical_curve.append(
            {
                "cloud_pct": cld,
                "optical_iou": round(opt_m, 4),
                "optical_ci95": [round(opt_ci[0], 4), round(opt_ci[1], 4)],
                "sar_iou": round(sar_mean, 4),
            }
        )

    # E13: Pairwise log_ratio_otsu vs multi-temporal timeseries_z & timeseries_student_t
    e13_rows: list[dict[str, Any]] = []
    for method in ("log_ratio_otsu", "timeseries_z", "timeseries_student_t"):
        ious: list[float] = []
        for s in samples:
            valid = s.label_raw != -1
            land_med = float(np.nanpercentile(s.vh_db[valid], 70))
            stack = np.stack(
                [
                    (land_med + rng.normal(0.0, 1.0, size=s.vh_db.shape)).astype(np.float32)
                    for _ in range(5)
                ],
                axis=0,
            )
            out = build_detector(DetectorConfig(method=method)).detect(
                s.vv_db,
                s.vh_db,
                valid,
                pre_vv_db=s.pre_vv_db,
                pre_vh_db=s.pre_vh_db,
                stack_vh_db=stack,
            )
            ious.append(compute_scene_metrics(out.mask, s.label_raw)["iou"])
        m_iou, ci = scene_bootstrap_ci(ious, seed=seed)
        e13_rows.append(
            {
                "method": method,
                "iou_mean": round(m_iou, 4),
                "iou_ci95": [round(ci[0], 4), round(ci[1], 4)],
            }
        )

    return {
        "sar_iou_mean": round(sar_mean, 4),
        "sar_iou_ci95": [round(sar_ci[0], 4), round(sar_ci[1], 4)],
        "optical_crossover_cloud_pct": crossover_cloud_pct,
        "e9_optical_curve": optical_curve,
        "e13_ts_vs_pairwise": e13_rows,
    }
