"""Config-driven detector runner, hyperparameter sweep, and side-by-side map renderer."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import rasterio
from numpy.typing import NDArray

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from echo_sar_core.detect.detectors import DetectorConfig, build_detector
from echo_sar_core.detect.postprocess import postprocess_flood_mask
from echo_sar_core.schemas import ChangeResult

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]


def _read_vv_vh(path: Path) -> tuple[FloatArray, FloatArray, BoolArray, Any, Any, float]:
    """Read VV/VH dB from either a 2-band S1Hand chip or a 6-band ProcessedScene COG."""
    with rasterio.open(path) as src:
        count = src.count
        if count >= 6:
            vv = src.read(3).astype(np.float32)
            vh = src.read(4).astype(np.float32)
            valid = (src.read(6) > 0.5) & np.isfinite(vv) & np.isfinite(vh)
        elif count >= 2:
            vv = src.read(1).astype(np.float32)
            vh = src.read(2).astype(np.float32)
            valid = np.isfinite(vv) & np.isfinite(vh)
        else:
            raise ValueError(f"Expected >=2 bands in {path}, got {count}")
        crs = src.crs
        transform = src.transform
        px_m = abs(float(src.res[0])) * 111320.0 if str(crs) == "EPSG:4326" else abs(src.res[0])
    return vv, vh, valid, crs, transform, px_m


def _write_cog(
    path: Path,
    arr: NDArray[Any],
    *,
    dtype: str,
    crs: Any,
    transform: Any,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype=dtype,
        crs=crs,
        transform=transform,
        compress="DEFLATE",
        tiled=True,
    ) as dst:
        dst.write(arr, 1)


def run_detector(
    config: DetectorConfig,
    post_path: Path,
    out_dir: Path,
    *,
    pre_path: Path | None = None,
    stack_vh_db: NDArray[np.float32] | None = None,
    hand_mask: BoolArray | None = None,
    slope_mask: BoolArray | None = None,
    shadow_mask: BoolArray | None = None,
    permanent_water_mask: BoolArray | None = None,
    hand_threshold_m: float | None = None,
) -> ChangeResult:
    """Run a single ChangeDetector end-to-end and emit ChangeResult + COG artifacts."""
    t0 = time.perf_counter()
    post_vv, post_vh, valid, crs, transform, px_m = _read_vv_vh(post_path)

    pre_vv: FloatArray | None = None
    pre_vh: FloatArray | None = None
    if pre_path is not None:
        pre_vv, pre_vh, pre_valid, _, _, _ = _read_vv_vh(pre_path)
        valid &= pre_valid

    detector = build_detector(config)
    det_out = detector.detect(
        post_vv,
        post_vh,
        valid,
        pre_vv_db=pre_vv,
        pre_vh_db=pre_vh,
        stack_vh_db=stack_vh_db,
    )

    clean_mask, comp_stats = postprocess_flood_mask(
        det_out.mask,
        morph_kernel_size=config.morph_kernel_size,
        min_mapping_unit_px=config.min_mapping_unit_px,
        fill_holes=config.fill_holes,
        hand_mask=hand_mask,
        slope_mask=slope_mask,
        shadow_mask=shadow_mask,
        permanent_water_mask=permanent_water_mask,
    )

    stem = f"{post_path.stem}_{config.method}"
    mask_cog = out_dir / f"{stem}_mask.tif"
    score_cog = out_dir / f"{stem}_score.tif"
    conf_cog = out_dir / f"{stem}_conf.tif"

    _write_cog(mask_cog, clean_mask.astype(np.uint8), dtype="uint8", crs=crs, transform=transform)
    _write_cog(score_cog, det_out.score, dtype="float32", crs=crs, transform=transform)
    _write_cog(conf_cog, det_out.confidence, dtype="float32", crs=crs, transform=transform)

    area_km2 = round(float(comp_stats["total_flood_px"]) * (px_m * px_m) / 1e6, 4)
    runtime_s = round(time.perf_counter() - t0, 4)

    result = ChangeResult(
        result_id=stem,
        post_scene_id=post_path.stem,
        pre_scene_id=pre_path.stem if pre_path else None,
        method=config.method,
        hand_threshold_m=hand_threshold_m,
        jrc_gsw_masked=permanent_water_mask is not None,
        mask_cog_path=str(mask_cog),
        score_cog_path=str(score_cog),
        probability_cog_path=str(conf_cog),
        flooded_area_km2=area_km2,
        runtime_seconds=runtime_s,
        parameters={**config.model_dump(), **det_out.parameters},
        component_stats=comp_stats,
    )
    (out_dir / f"{stem}_result.json").write_text(
        result.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return result


def sweep_detectors(
    configs: list[DetectorConfig],
    post_path: Path,
    out_dir: Path,
    *,
    pre_path: Path | None = None,
    stack_vh_db: NDArray[np.float32] | None = None,
    label_path: Path | None = None,
) -> tuple[list[ChangeResult], Path | None]:
    """Run multiple DetectorConfigs, log summary JSON, and render side-by-side PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[ChangeResult] = []
    for cfg in configs:
        res = run_detector(
            cfg,
            post_path,
            out_dir,
            pre_path=pre_path,
            stack_vh_db=stack_vh_db,
        )
        results.append(res)

    summary = [r.model_dump(mode="json") for r in results]
    (out_dir / "sweep_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    fig_path: Path | None = None
    if results:
        _, post_vh, _, _, _, _ = _read_vv_vh(post_path)
        n_panels = 1 + (1 if label_path else 0) + len(results)
        cols = min(4, n_panels)
        rows = (n_panels + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 3.2 * rows))
        ax_list = np.atleast_1d(axes).ravel()

        ax_list[0].imshow(post_vh, cmap="gray", vmin=-30, vmax=0)
        ax_list[0].set_title("Post VH (dB)")
        ax_list[0].axis("off")
        idx = 1

        if label_path is not None and label_path.exists():
            with rasterio.open(label_path) as lsrc:
                lbl = lsrc.read(1)
            ax_list[idx].imshow(lbl == 1, cmap="Blues", vmin=0, vmax=1)
            ax_list[idx].set_title("Ground Truth")
            ax_list[idx].axis("off")
            idx += 1

        for res in results:
            with rasterio.open(res.mask_cog_path) as msrc:
                m = msrc.read(1)
            ax_list[idx].imshow(m, cmap="Blues", vmin=0, vmax=1)
            ax_list[idx].set_title(f"{res.method}\n({res.flooded_area_km2:.2f} km²)")
            ax_list[idx].axis("off")
            idx += 1

        for j in range(idx, len(ax_list)):
            ax_list[j].axis("off")

        fig_path = out_dir / f"{post_path.stem}_comparison.png"
        fig.tight_layout()
        fig.savefig(fig_path, dpi=130)
        plt.close(fig)

    return results, fig_path
