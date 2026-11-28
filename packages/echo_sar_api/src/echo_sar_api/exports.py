"""Export utilities: GeoJSON polygons, GeoTIFF passthrough, and PDF technical reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import rasterio
from rasterio.features import shapes

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def mask_cog_to_geojson(mask_cog: Path) -> dict[str, Any]:
    """Vectorize flooded pixels (value == 1) from a mask COG into GeoJSON FeatureCollection."""
    with rasterio.open(mask_cog) as src:
        arr = src.read(1)
        transform = src.transform
        crs = str(src.crs)
        features: list[dict[str, Any]] = []
        for geom, val in shapes(arr, mask=(arr == 1), transform=transform):
            if int(val) == 1:
                features.append(
                    {
                        "type": "Feature",
                        "properties": {"class": "flood", "value": 1, "crs": crs},
                        "geometry": geom,
                    }
                )
    return {"type": "FeatureCollection", "features": features}


def render_job_pdf_report(job: dict[str, Any], out_pdf: Path) -> Path:
    """Generate a PDF technical report from a completed detection job result."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    res = job.get("result") or {}
    with PdfPages(out_pdf) as pdf:
        fig, ax = plt.subplots(figsize=(8.27, 11.69))
        ax.axis("off")
        lines = [
            "ECHO-SAR Technical Flood Detection Report",
            f"Job ID: {job.get('job_id')}",
            f"Type: {job.get('job_type')} | Status: {job.get('status')}",
            f"Created: {job.get('created_at')}",
            "",
            f"Method: {res.get('method', 'N/A')}",
            f"Post Scene: {res.get('post_scene_id', 'N/A')}",
            f"Flooded Area (km2): {res.get('flooded_area_km2', 'N/A')}",
            f"Runtime (s): {res.get('runtime_seconds', 'N/A')}",
            "",
            "Parameters:",
            json.dumps(res.get("parameters", {}), indent=2)[:800],
            "",
            "Component Statistics:",
            json.dumps(res.get("component_stats", {}), indent=2),
        ]
        ax.text(0.06, 0.94, "\n".join(lines), va="top", family="monospace", fontsize=9)
        pdf.savefig(fig)
        plt.close(fig)
    return out_pdf
