"""Per-scene QC reports (JSON + PNG) and E3b preprocessing-path comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import rasterio
from numpy.typing import NDArray

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from echo_sar_core.speckle import db_to_linear, estimate_enl


def generate_scene_qc_report(
    processed_cog: Path,
    out_dir: Path,
    *,
    raw_s1_path: Path | None = None,
) -> tuple[Path, Path]:
    """Generate per-scene QC JSON and PNG (histograms, nodata %, ENL before/after, border noise)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with rasterio.open(processed_cog) as src:
        vv_lin = src.read(1)
        vh_lin = src.read(2)
        vv_db = src.read(3)
        vh_db = src.read(4)
        valid = src.read(6) > 0.5
        crs = str(src.crs)
        bounds = tuple(src.bounds)

    nodata_pct = round(float(1.0 - np.mean(valid)) * 100.0, 3)
    enl_after_vv = estimate_enl(vv_lin, mask=valid)
    enl_after_vh = estimate_enl(vh_lin, mask=valid)

    enl_before_vh: float | None = None
    if raw_s1_path is not None and raw_s1_path.exists():
        with rasterio.open(raw_s1_path) as rsrc:
            raw_vh_db = rsrc.read(2).astype(np.float32)
            raw_valid = np.isfinite(raw_vh_db)
            enl_before_vh = estimate_enl(
                db_to_linear(np.nan_to_num(raw_vh_db, nan=-35.0)), raw_valid
            )

    # Border-noise heuristic: fraction of valid pixels with VH < -30 dB
    border_noise_pct = (
        round(float(np.mean(vh_db[valid] < -30.0)) * 100.0, 3) if np.any(valid) else 0.0
    )

    qc: dict[str, Any] = {
        "cog_path": str(processed_cog),
        "crs": crs,
        "bounds": bounds,
        "nodata_pct": nodata_pct,
        "border_noise_vh_lt_m30db_pct": border_noise_pct,
        "enl_before_vh": round(enl_before_vh, 3) if enl_before_vh is not None else None,
        "enl_after_vv": round(enl_after_vv, 3) if np.isfinite(enl_after_vv) else None,
        "enl_after_vh": round(enl_after_vh, 3) if np.isfinite(enl_after_vh) else None,
        "vv_db_mean": round(float(np.nanmean(vv_db[valid])), 3) if np.any(valid) else None,
        "vh_db_mean": round(float(np.nanmean(vh_db[valid])), 3) if np.any(valid) else None,
        "geolocation_sanity_ok": bool(crs and bounds[2] > bounds[0] and bounds[3] > bounds[1]),
    }

    json_path = out_dir / f"{processed_cog.stem}_qc.json"
    json_path.write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(vv_db[valid].ravel(), bins=40, alpha=0.7, label="VV (dB)")
    axes[0].hist(vh_db[valid].ravel(), bins=40, alpha=0.7, label="VH (dB)")
    axes[0].set_title("Backscatter Histograms (dB)")
    axes[0].set_xlabel("dB")
    axes[0].legend()

    axes[1].imshow(vh_db, cmap="gray", vmin=-30, vmax=0)
    axes[1].set_title(f"VH (dB) | Nodata {nodata_pct:.1f}%")
    axes[1].axis("off")

    png_path = out_dir / f"{processed_cog.stem}_qc.png"
    fig.tight_layout()
    fig.savefig(png_path, dpi=120)
    plt.close(fig)

    return json_path, png_path


def compare_backends_e3b(
    cog_a: Path,
    cog_b: Path,
    out_json: Path,
    *,
    label_a: str = "backend_a",
    label_b: str = "backend_b",
) -> dict[str, Any]:
    """Compare two preprocessed COGs (E3b): pixel-wise diff stats, correlation, JS divergence."""
    with rasterio.open(cog_a) as sa, rasterio.open(cog_b) as sb:
        vh_a: NDArray[np.float32] = sa.read(4)
        vh_b: NDArray[np.float32] = sb.read(4)

    valid = np.isfinite(vh_a) & np.isfinite(vh_b)
    a = vh_a[valid].astype(np.float64)
    b = vh_b[valid].astype(np.float64)
    diff = a - b

    corr = float(np.corrcoef(a, b)[0, 1]) if a.size > 1 and np.std(a) > 0 and np.std(b) > 0 else 1.0

    # Histogram Jensen-Shannon divergence over [-35, 5] dB
    bins = np.linspace(-35.0, 5.0, 41)
    ha, _ = np.histogram(a, bins=bins, density=True)
    hb, _ = np.histogram(b, bins=bins, density=True)
    pa = (ha + 1e-12) / np.sum(ha + 1e-12)
    pb = (hb + 1e-12) / np.sum(hb + 1e-12)
    pm = 0.5 * (pa + pb)
    js_div = float(0.5 * np.sum(pa * np.log2(pa / pm)) + 0.5 * np.sum(pb * np.log2(pb / pm)))

    report = {
        "pair": f"{label_a}_vs_{label_b}",
        "n_valid_pixels": int(a.size),
        "mean_diff_db": round(float(np.mean(diff)), 5),
        "rmse_db": round(float(np.sqrt(np.mean(diff * diff))), 5),
        "max_abs_diff_db": round(float(np.max(np.abs(diff))), 5),
        "pearson_r": round(corr, 6),
        "js_divergence_bits": round(js_div, 6),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
