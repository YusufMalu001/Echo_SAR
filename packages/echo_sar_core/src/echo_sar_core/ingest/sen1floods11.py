"""Sen1Floods11 dataset loader and deterministic synthetic SAR chip generator.

File format verified by inspecting live GCS v1.1 GeoTIFFs (e.g., Ghana_103272_S1Hand.tif):
- S1Hand: GeoTIFF, EPSG:4326, shape (2, 512, 512), dtype float32, nodata=NaN,
  band 1 = VV (dB), band 2 = VH (dB), ~10 m pixel spacing (~8.983e-5 deg).
- LabelHand: GeoTIFF, EPSG:4326, shape (1, 512, 512), dtype int16, nodata=None,
  values: -1 = No Data / Not Valid, 0 = Not Water, 1 = Water.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Literal

import numpy as np
import rasterio
from rasterio.transform import from_origin

from echo_sar_core.schemas import Sen1Floods11Chip

LABEL_CODES: dict[int, str] = {-1: "no_data", 0: "not_water", 1: "water"}


def load_split_csv(csv_path: Path) -> list[tuple[str, str]]:
    """Load (s1_filename, label_filename) pairs from a Sen1Floods11 split CSV."""
    pairs: list[tuple[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if len(row) >= 2 and row[0].strip().endswith(".tif"):
                pairs.append((row[0].strip(), row[1].strip()))
    return pairs


def load_chip(
    s1_path: Path,
    *,
    label_path: Path | None = None,
    weak_label_path: Path | None = None,
    event: str = "",
    chip_id: str = "",
    split: Literal["train", "valid", "test", "unknown"] = "unknown",
) -> tuple[Sen1Floods11Chip, np.ndarray, np.ndarray | None]:
    """Load a Sen1Floods11 S1 chip and optional hand/weak label array."""
    parts = s1_path.stem.split("_")
    inferred_event = event or (parts[0] if len(parts) >= 2 else "unknown")
    inferred_id = chip_id or (parts[1] if len(parts) >= 2 else s1_path.stem)

    with rasterio.open(s1_path) as src:
        s1_data = src.read().astype(np.float32)
        crs = str(src.crs) if src.crs else "UNKNOWN"
        band_names = tuple(
            desc if desc else f"band_{idx + 1}" for idx, desc in enumerate(src.descriptions)
        )
        nodata = float(src.nodata) if src.nodata is not None else None

    label_arr: np.ndarray | None = None
    active_label = label_path or weak_label_path
    if active_label is not None:
        with rasterio.open(active_label) as lsrc:
            label_arr = lsrc.read(1).astype(np.int16)

    chip = Sen1Floods11Chip(
        event=inferred_event,
        chip_id=inferred_id,
        split=split,
        s1_path=str(s1_path),
        label_path=str(label_path) if label_path else None,
        weak_label_path=str(weak_label_path) if weak_label_path else None,
        s1_shape=(int(s1_data.shape[0]), int(s1_data.shape[1]), int(s1_data.shape[2])),
        crs=crs,
        band_names=band_names,
        units="dB",
        nodata_value=nodata,
        label_codes=LABEL_CODES,
    )
    return chip, s1_data, label_arr


def generate_synthetic_chip(
    dest_dir: Path,
    event: str = "Synthetic",
    chip_id: str = "000001",
    *,
    size: int = 128,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Generate a deterministic synthetic Sen1Floods11-compatible S1 + Label GeoTIFF pair."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    yy, xx = np.ogrid[:size, :size]
    river_center = size * 0.5 + 10.0 * np.sin(yy / 15.0)
    water_mask = np.abs(xx - river_center) < (size * 0.12)

    # Gamma-distributed multiplicative speckle (L=4.4 looks) converted to dB
    vv_lin = np.where(water_mask, 0.015, 0.12) * rng.gamma(
        shape=4.4, scale=1.0 / 4.4, size=(size, size)
    )
    vh_lin = np.where(water_mask, 0.004, 0.03) * rng.gamma(
        shape=4.4, scale=1.0 / 4.4, size=(size, size)
    )
    vv_db = (10.0 * np.log10(np.clip(vv_lin, 1e-6, None))).astype(np.float32)
    vh_db = (10.0 * np.log10(np.clip(vh_lin, 1e-6, None))).astype(np.float32)

    label = np.where(water_mask, 1, 0).astype(np.int16)
    transform = from_origin(91.5, 26.5, 8.983152841195215e-05, 8.983152841195215e-05)

    s1_path = dest_dir / f"{event}_{chip_id}_S1Hand.tif"
    lbl_path = dest_dir / f"{event}_{chip_id}_LabelHand.tif"

    with rasterio.open(
        s1_path,
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=2,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=np.nan,
    ) as dst:
        dst.write(vv_db, 1)
        dst.write(vh_db, 2)
        dst.set_band_description(1, "VV")
        dst.set_band_description(2, "VH")

    with rasterio.open(
        lbl_path,
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=1,
        dtype="int16",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(label, 1)

    return s1_path, lbl_path
