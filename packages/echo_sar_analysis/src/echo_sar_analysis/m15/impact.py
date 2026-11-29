"""M15 exposure, impact uncertainty propagation, and OGC GeoPackage + PDF report generation."""

from __future__ import annotations

import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.features import shapes
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject
from shapely.geometry import shape

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from echo_sar_core.hydrology import DepthResult, estimate_flood_depth_fwdet

BoolArray = NDArray[np.bool_]
FloatArray = NDArray[np.float32]


@dataclass(frozen=True)
class ExposureMetrics:
    """Impact metrics for one flood extent realization."""

    flooded_area_km2: float
    exposed_population: float
    flooded_cropland_km2: float
    flooded_builtup_km2: float
    flooded_road_km: float
    mean_depth_m: float
    p95_depth_m: float


def reproject_worldpop_to_chip(
    worldpop_tif: Path,
    ref_raster: Path,
) -> FloatArray:
    """Reproject WorldPop 1km population counts to chip grid (conserving per-pixel density)."""
    with rasterio.open(ref_raster) as ref:
        h, w = ref.height, ref.width
        dst_crs = ref.crs
        dst_transform = ref.transform

    pop_arr = np.zeros((h, w), dtype=np.float32)
    with rasterio.open(worldpop_tif) as wsrc:
        # Scale 1km pixel count (~100x100 = 10,000 10m pixels) to 10m pixel count
        src_res_deg = abs(wsrc.transform.a)
        dst_res_deg = abs(dst_transform.a)
        area_ratio = (dst_res_deg / src_res_deg) ** 2
        reproject(
            source=rasterio.band(wsrc, 1),
            destination=pop_arr,
            src_transform=wsrc.transform,
            src_crs=wsrc.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
        )
        pop_arr = np.where((pop_arr < 0) | (~np.isfinite(pop_arr)), 0.0, pop_arr * area_ratio)
    return pop_arr.astype(np.float32)


def compute_exposure_for_mask(
    flood_mask: BoolArray,
    dem: FloatArray,
    *,
    population_per_px: FloatArray | None = None,
    worldcover: NDArray[np.integer[Any]] | None = None,
    road_mask: BoolArray | None = None,
    pixel_area_km2: float = 1e-4,
    pixel_size_km: float = 0.01,
) -> tuple[ExposureMetrics, DepthResult]:
    """Compute flooded area, exposed population, cropland, built-up, roads, and FwDET depth."""
    mask = np.asarray(flood_mask, dtype=bool)
    depth_res = estimate_flood_depth_fwdet(mask, dem)
    area_km2 = float(np.count_nonzero(mask)) * pixel_area_km2

    pop = float(np.sum(np.nan_to_num(population_per_px, nan=0.0)[mask])) if population_per_px is not None else 0.0
    if worldcover is not None:
        crop_km2 = float(np.count_nonzero(mask & (worldcover == 40))) * pixel_area_km2
        built_km2 = float(np.count_nonzero(mask & (worldcover == 50))) * pixel_area_km2
    else:
        crop_km2 = 0.0
        built_km2 = 0.0

    road_km = float(np.count_nonzero(mask & road_mask)) * pixel_size_km if road_mask is not None else 0.0
    return (
        ExposureMetrics(
            flooded_area_km2=round(area_km2, 4),
            exposed_population=round(pop, 1),
            flooded_cropland_km2=round(crop_km2, 4),
            flooded_builtup_km2=round(built_km2, 4),
            flooded_road_km=round(road_km, 4),
            mean_depth_m=depth_res.mean_depth_m,
            p95_depth_m=depth_res.p95_depth_m,
        ),
        depth_res,
    )


def write_flood_geopackage(
    flood_mask: BoolArray,
    transform: Affine,
    out_gpkg: Path,
    *,
    event_name: str,
    epsg: int = 4326,
) -> Path:
    """Write flood extent polygons to a valid OGC GeoPackage (.gpkg) using sqlite3 + shapely."""
    out_gpkg.parent.mkdir(parents=True, exist_ok=True)
    if out_gpkg.exists():
        out_gpkg.unlink()

    polys = [
        shape(geom)
        for geom, val in shapes(flood_mask.astype(np.uint8), mask=flood_mask, transform=transform)
        if val == 1
    ]

    conn = sqlite3.connect(out_gpkg)
    cur = conn.cursor()
    cur.execute("PRAGMA application_id = 0x47504B47;")  # 'GPKG'
    cur.execute(
        "CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT NOT NULL, srs_id INTEGER NOT NULL PRIMARY KEY, "
        "organization TEXT NOT NULL, organization_coordsys_id INTEGER NOT NULL, definition TEXT NOT NULL, description TEXT);"
    )
    cur.execute(
        "INSERT INTO gpkg_spatial_ref_sys VALUES ('WGS 84', 4326, 'EPSG', 4326, "
        "'GEOGCS[\"WGS 84\",DATUM[\"WGS_1984\",SPHEROID[\"WGS 84\",6378137,298.257223563]],PRIMEM[\"Greenwich\",0],UNIT[\"degree\",0.0174532925199433]]', 'WGS84');"
    )
    cur.execute(
        "CREATE TABLE gpkg_contents (table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL, "
        "identifier TEXT UNIQUE, description TEXT DEFAULT '', last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), "
        "min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE, srs_id INTEGER);"
    )
    cur.execute(
        "CREATE TABLE gpkg_geometry_columns (table_name TEXT NOT NULL, column_name TEXT NOT NULL, "
        "geometry_type_name TEXT NOT NULL, srs_id INTEGER NOT NULL, z TINYINT NOT NULL, m TINYINT NOT NULL, "
        "CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name));"
    )
    cur.execute("CREATE TABLE flood_extent (fid INTEGER PRIMARY KEY AUTOINCREMENT, event TEXT, area_deg2 REAL, geom BLOB);")

    min_x = min_y = max_x = max_y = 0.0
    if polys:
        bounds = [p.bounds for p in polys]
        min_x = min(b[0] for b in bounds)
        min_y = min(b[1] for b in bounds)
        max_x = max(b[2] for b in bounds)
        max_y = max(b[3] for b in bounds)
        for p in polys:
            # GeoPackage Binary header: 'GP', version=0, flags=1 (little-endian, no envelope), srs_id=4326
            gp_header = b"GP" + struct.pack("<BBi", 0, 1, epsg)
            cur.execute(
                "INSERT INTO flood_extent (event, area_deg2, geom) VALUES (?, ?, ?)",
                (event_name, float(p.area), gp_header + p.wkb),
            )

    cur.execute(
        "INSERT INTO gpkg_contents (table_name, data_type, identifier, description, min_x, min_y, max_x, max_y, srs_id) "
        "VALUES ('flood_extent', 'features', 'flood_extent', ?, ?, ?, ?, ?, ?);",
        (f"ECHO-SAR flood extent for {event_name}", min_x, min_y, max_x, max_y, epsg),
    )
    cur.execute(
        "INSERT INTO gpkg_geometry_columns VALUES ('flood_extent', 'geom', 'GEOMETRY', ?, 0, 0);",
        (epsg,),
    )
    conn.commit()
    conn.close()
    return out_gpkg


def write_impact_pdf_report(
    out_pdf: Path,
    *,
    event_name: str,
    flood_mask: BoolArray,
    depth_m: FloatArray,
    impact_summary: dict[str, Any],
    cfg_hash: str,
) -> Path:
    """Generate automated 1-page PDF impact report with extent, FwDET depth, and uncertainty bars."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_pdf) as pdf:
        fig = plt.figure(figsize=(11, 7), dpi=150)
        gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0])

        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(flood_mask, cmap="Blues")
        ax1.set_title("Flood Extent (Connectivity-Filtered)")
        ax1.axis("off")

        ax2 = fig.add_subplot(gs[0, 1])
        im = ax2.imshow(np.where(flood_mask, depth_m, np.nan), cmap="viridis", vmin=0, vmax=3.0)
        ax2.set_title("FwDET Flood Depth (m) [UNVALIDATED]")
        ax2.axis("off")
        fig.colorbar(im, ax=ax2, fraction=0.046)

        ax3 = fig.add_subplot(gs[1, :])
        metrics = ["Flooded Area (km2)", "Exposed Pop (x100)", "Cropland (km2)", "Built-up (km2)"]
        keys = ["flooded_area_km2", "exposed_population", "flooded_cropland_km2", "flooded_builtup_km2"]
        scales = [1.0, 0.01, 1.0, 1.0]
        means = [impact_summary[k]["mean"] * sc for k, sc in zip(keys, scales, strict=True)]
        lo_e = [(impact_summary[k]["mean"] - impact_summary[k]["min"]) * sc for k, sc in zip(keys, scales, strict=True)]
        hi_e = [(impact_summary[k]["max"] - impact_summary[k]["mean"]) * sc for k, sc in zip(keys, scales, strict=True)]
        ax3.bar(metrics, means, yerr=[lo_e, hi_e], capsize=5, color="#2b6cb0", alpha=0.88)
        ax3.set_ylabel("Impact Value (Ensemble Min-Max Uncertainty)")
        ax3.grid(axis="y", alpha=0.25)

        fig.suptitle(
            f"ECHO-SAR Impact Report | {event_name} | Ref: {impact_summary.get('reference_strength', 'STRONG')} [cfg:{cfg_hash}]",
            fontsize=10,
        )
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    return out_pdf
