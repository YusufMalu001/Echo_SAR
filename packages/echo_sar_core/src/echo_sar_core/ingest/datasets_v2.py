"""v2 dataset loaders and manifest builders for Sen1Floods11 (hand + weak), Kuro Siwo, and UrbanSARFloods."""

from __future__ import annotations

import hashlib
import io
import json
import math
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window

SEN1FLOODS11_GCS = "https://storage.googleapis.com/sen1floods11/v1.1"
SEN1FLOODS11_SPLITS = (
    ("train", f"{SEN1FLOODS11_GCS}/splits/flood_handlabeled/flood_train_data.csv"),
    ("valid", f"{SEN1FLOODS11_GCS}/splits/flood_handlabeled/flood_valid_data.csv"),
    ("test", f"{SEN1FLOODS11_GCS}/splits/flood_handlabeled/flood_test_data.csv"),
    ("bolivia_ood", f"{SEN1FLOODS11_GCS}/splits/flood_handlabeled/flood_bolivia_data.csv"),
)
KURO_SIWO_TEST_SHARD0 = (
    "https://huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-Webdataset/resolve/main/test_GRD/shard-00000.tar"
)
URBANSAR_ORIG_BASE = (
    "https://huggingface.co/datasets/S1Floodbenchmark/UrbanSARFloods_v1/resolve/main/testing_case_orig"
)
URBANSAR_EVENTS = (
    "20210727_Weihui",
    "20230609_NovaKakhovka",
    "20231201_Jubba_1",
    "20231201_Jubba_2",
)


@dataclass(frozen=True)
class ChipRecord:
    """Manifest entry for a single dataset chip."""

    dataset: str
    event: str
    chip_id: str
    split: str
    label_provenance: str
    training_only: bool
    s1_path: str
    label_path: str
    jrc_path: str | None = None
    dem_path: str | None = None
    extra: dict[str, Any] | None = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_if_missing(url: str, dest: Path, timeout: int = 30) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size == 0:
        urllib.request.urlretrieve(url, dest)
    return dest


def _dem_tile_url(lat_floor: int, lon_floor: int) -> str:
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lon_floor >= 0 else "W"
    tile = f"Copernicus_DSM_COG_10_{ns}{abs(lat_floor):02d}_00_{ew}{abs(lon_floor):03d}_00_DEM"
    return f"/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{tile}/{tile}.tif"


def cache_copernicus_dem_for_raster(ref_raster: Path, out_dem: Path) -> Path:
    """Cache Copernicus DEM GLO-30 reprojected onto `ref_raster`'s exact grid."""
    if out_dem.exists() and out_dem.stat().st_size > 0:
        return out_dem
    out_dem.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(ref_raster) as src:
        meta = src.meta.copy()
        bounds = src.bounds
        dst_crs = src.crs
        dst_transform = src.transform
        h, w = src.height, src.width

    lat_f = math.floor(bounds.bottom)
    lon_f = math.floor(bounds.left)
    dem_arr = np.zeros((h, w), dtype=np.float32)
    with rasterio.open(_dem_tile_url(lat_f, lon_f)) as dsrc:
        reproject(
            source=rasterio.band(dsrc, 1),
            destination=dem_arr,
            src_transform=dsrc.transform,
            src_crs=dsrc.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
        )
    meta.update(count=1, dtype="float32", nodata=None)
    with rasterio.open(out_dem, "w", **meta) as dst:
        dst.write(dem_arr, 1)
    return out_dem


def ingest_sen1floods11_hand_all(
    data_dir: Path = Path("data"),
    manifest_path: Path = Path("manifests/v2/sen1floods11_hand_all.json"),
    *,
    max_workers: int = 8,
    cache_dem: bool = True,
) -> dict[str, Any]:
    """Download and manifest the full 446-chip Sen1Floods11 hand-labeled dataset."""
    rows: list[tuple[str, str, str, str]] = []
    seen_chips: set[str] = set()
    for split_name, csv_url in SEN1FLOODS11_SPLITS:
        with urllib.request.urlopen(csv_url, timeout=20) as r:
            for line in r.read().decode().strip().splitlines():
                s1_file, lbl_file = [x.strip() for x in line.split(",")[:2]]
                chip_id = s1_file.replace("_S1Hand.tif", "")
                if chip_id in seen_chips:
                    continue
                seen_chips.add(chip_id)
                event = chip_id.split("_")[0]
                rows.append((split_name, event, chip_id, s1_file))

    base_out = data_dir / "raw" / "sen1floods11_hand"

    def _fetch_one(item: tuple[str, str, str, str]) -> dict[str, Any]:
        split_name, event, chip_id, s1_file = item
        lbl_file = f"{chip_id}_LabelHand.tif"
        jrc_file = f"{chip_id}_JRCWaterHand.tif"
        s1_p = _download_if_missing(
            f"{SEN1FLOODS11_GCS}/data/flood_events/HandLabeled/S1Hand/{s1_file}",
            base_out / "S1Hand" / s1_file,
        )
        lbl_p = _download_if_missing(
            f"{SEN1FLOODS11_GCS}/data/flood_events/HandLabeled/LabelHand/{lbl_file}",
            base_out / "LabelHand" / lbl_file,
        )
        jrc_p = _download_if_missing(
            f"{SEN1FLOODS11_GCS}/data/flood_events/HandLabeled/JRCWaterHand/{jrc_file}",
            base_out / "JRCWaterHand" / jrc_file,
        )
        dem_p_str: str | None = None
        if cache_dem:
            dem_p = cache_copernicus_dem_for_raster(
                s1_p, base_out / "CopernicusDEM" / f"{chip_id}_CopernicusDEM.tif"
            )
            dem_p_str = str(dem_p.relative_to(data_dir))
        return {
            "dataset": "sen1floods11_hand",
            "event": event,
            "chip_id": chip_id,
            "split": split_name,
            "label_provenance": "hand-made",
            "training_only": False,
            "s1_path": str(s1_p.relative_to(data_dir)),
            "label_path": str(lbl_p.relative_to(data_dir)),
            "jrc_path": str(jrc_p.relative_to(data_dir)),
            "dem_path": dem_p_str,
            "s1_sha256": _sha256_file(s1_p),
            "label_sha256": _sha256_file(lbl_p),
        }

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_fetch_one, row) for row in rows]
        for fut in as_completed(futs):
            records.append(fut.result())

    records.sort(key=lambda r: (r["event"], r["chip_id"]))
    payload = {
        "dataset": "sen1floods11_hand",
        "generated_at": datetime.now(UTC).isoformat(),
        "n_chips": len(records),
        "events": sorted({r["event"] for r in records}),
        "label_provenance": "hand-made",
        "training_only": False,
        "records": records,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2))
    return payload


def ingest_sen1floods11_weak_subset(
    data_dir: Path = Path("data"),
    manifest_path: Path = Path("manifests/v2/sen1floods11_weak_train.json"),
    *,
    cap: int = 40,
    seed: int = 42,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Sample and manifest a training-only subset of Sen1Floods11 WeaklyLabeled chips."""
    list_url = (
        "https://storage.googleapis.com/storage/v1/b/sen1floods11/o"
        "?prefix=v1.1/data/flood_events/WeaklyLabeled/S1Weak/&maxResults=500"
    )
    with urllib.request.urlopen(list_url, timeout=20) as r:
        items = json.loads(r.read().decode()).get("items", [])
    names = sorted(i["name"].split("/")[-1] for i in items if i["name"].endswith("_S1Weak.tif"))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(names), size=min(cap, len(names)), replace=False)
    chosen = [names[int(i)] for i in sorted(idx)]

    base_out = data_dir / "raw" / "sen1floods11_weak"

    def _fetch_weak(s1_name: str) -> dict[str, Any]:
        chip_id = s1_name.replace("_S1Weak.tif", "")
        lbl_name = f"{chip_id}_S2IndexLabelWeak.tif"
        s1_p = _download_if_missing(
            f"{SEN1FLOODS11_GCS}/data/flood_events/WeaklyLabeled/S1Weak/{s1_name}",
            base_out / "S1Weak" / s1_name,
        )
        lbl_p = _download_if_missing(
            f"{SEN1FLOODS11_GCS}/data/flood_events/WeaklyLabeled/S2IndexLabelWeak/{lbl_name}",
            base_out / "S2IndexLabelWeak" / lbl_name,
        )
        return {
            "dataset": "sen1floods11_weak",
            "event": chip_id.split("_")[0],
            "chip_id": chip_id,
            "split": "weak_train",
            "label_provenance": "weak",
            "training_only": True,
            "s1_path": str(s1_p.relative_to(data_dir)),
            "label_path": str(lbl_p.relative_to(data_dir)),
            "s1_sha256": _sha256_file(s1_p),
            "label_sha256": _sha256_file(lbl_p),
        }

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for fut in as_completed([pool.submit(_fetch_weak, n) for n in chosen]):
            records.append(fut.result())
    records.sort(key=lambda r: r["chip_id"])

    payload = {
        "dataset": "sen1floods11_weak",
        "generated_at": datetime.now(UTC).isoformat(),
        "sampling_seed": seed,
        "cap": cap,
        "n_chips": len(records),
        "label_provenance": "weak",
        "training_only": True,
        "records": records,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2))
    return payload


def ingest_kuro_siwo_ood_subset(
    data_dir: Path = Path("data"),
    manifest_path: Path = Path("manifests/v2/kuro_siwo_ood.json"),
    *,
    cap: int = 24,
    seed: int = 42,
    scan_limit: int = 120,
) -> dict[str, Any]:
    """Stream Kuro-Siwo test_GRD shard-00000.tar and cache a capped OOD subset with flood pixels."""
    out_dir = data_dir / "raw" / "kuro_siwo_ood"
    out_dir.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, dict[str, bytes]] = {}
    req = urllib.request.Request(KURO_SIWO_TEST_SHARD0)
    with urllib.request.urlopen(req, timeout=60) as resp:
        with tarfile.open(fileobj=resp, mode="r|") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                prefix, suffix = member.name.split(".", 1)
                if len(grouped) >= scan_limit and prefix not in grouped:
                    break
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                grouped.setdefault(prefix, {})[suffix] = fobj.read()

    # Filter to chips with valid pixels and non-empty flood (class 2) or water
    candidates: list[str] = []
    for k, parts in sorted(grouped.items()):
        if not {"flood_vv.npy", "flood_vh.npy", "sec1_vv.npy", "sec1_vh.npy", "dem.npy", "mask.npy", "valid_mask.npy"}.issubset(parts):
            continue
        m = np.load(io.BytesIO(parts["mask.npy"]), allow_pickle=False)
        if np.any(m == 2):
            candidates.append(k)

    rng = np.random.default_rng(seed)
    if len(candidates) > cap:
        chosen_idx = sorted(rng.choice(len(candidates), size=cap, replace=False).tolist())
        chosen = [candidates[i] for i in chosen_idx]
    else:
        chosen = candidates

    records: list[dict[str, Any]] = []
    for key in chosen:
        parts = grouped[key]
        info = json.loads(parts["info.json"].decode()) if "info.json" in parts else {}
        event_id = str(info.get("actid") or info.get("event") or f"kuro_siwo_{key}")
        chip_path = out_dir / f"{key}.npz"
        vv_lin = np.load(io.BytesIO(parts["flood_vv.npy"]), allow_pickle=False)[0]
        vh_lin = np.load(io.BytesIO(parts["flood_vh.npy"]), allow_pickle=False)[0]
        pre_vv_lin = np.load(io.BytesIO(parts["sec1_vv.npy"]), allow_pickle=False)[0]
        pre_vh_lin = np.load(io.BytesIO(parts["sec1_vh.npy"]), allow_pickle=False)[0]
        dem = np.load(io.BytesIO(parts["dem.npy"]), allow_pickle=False)[0]
        mask_raw = np.load(io.BytesIO(parts["mask.npy"]), allow_pickle=False)[0].astype(np.int16)
        valid_m = np.load(io.BytesIO(parts["valid_mask.npy"]), allow_pickle=False)[0] > 0.5
        np.savez_compressed(
            chip_path,
            vv_lin=vv_lin.astype(np.float32),
            vh_lin=vh_lin.astype(np.float32),
            pre_vv_lin=pre_vv_lin.astype(np.float32),
            pre_vh_lin=pre_vh_lin.astype(np.float32),
            dem=dem.astype(np.float32),
            mask_raw=mask_raw,
            valid_mask=valid_m,
        )
        records.append(
            {
                "dataset": "kuro_siwo",
                "event": event_id,
                "chip_id": f"ks_{key}",
                "split": "test_ood",
                "label_provenance": "hand-made",
                "training_only": False,
                "npz_path": str(chip_path.relative_to(data_dir)),
                "sha256": _sha256_file(chip_path),
                "info": info,
            }
        )

    payload = {
        "dataset": "kuro_siwo",
        "source": KURO_SIWO_TEST_SHARD0,
        "license": "CC-BY-4.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "sampling_seed": seed,
        "scan_limit": scan_limit,
        "cap": cap,
        "n_chips": len(records),
        "records": records,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2))
    return payload


def ingest_urbansarfloods_ood_subset(
    data_dir: Path = Path("data"),
    manifest_path: Path = Path("manifests/v2/urbansarfloods_ood.json"),
    *,
    windows_per_event: int = 3,
    chip_size: int = 512,
    seed: int = 42,
) -> dict[str, Any]:
    """Sample non-empty 512x512 windows from UrbanSARFloods testing_case_orig via /vsicurl/."""
    out_dir = data_dir / "raw" / "urbansarfloods_ood"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []

    for ev in URBANSAR_EVENTS:
        sar_url = f"/vsicurl/{URBANSAR_ORIG_BASE}/{ev}/{ev}_SAR.tif"
        gt_url = f"/vsicurl/{URBANSAR_ORIG_BASE}/{ev}/{ev}_GT.tif"
        with rasterio.open(gt_url) as gsrc, rasterio.open(sar_url) as ssrc:
            h, w = gsrc.height, gsrc.width
            # Sample candidate windows and keep ones with >0.5% positive pixels
            kept = 0
            attempts = 0
            while kept < windows_per_event and attempts < 25:
                attempts += 1
                y0 = int(rng.integers(0, max(1, h - chip_size)))
                x0 = int(rng.integers(0, max(1, w - chip_size)))
                win = Window(x0, y0, chip_size, chip_size)
                gt = gsrc.read(1, window=win)
                pos_frac = float(np.mean(gt > 0))
                if pos_frac < 0.005:
                    continue
                sar = ssrc.read(window=win)
                chip_id = f"{ev}_y{y0}_x{x0}"
                chip_path = out_dir / f"{chip_id}.npz"
                np.savez_compressed(
                    chip_path,
                    sar=sar.astype(np.float32),
                    gt=gt.astype(np.float32),
                )
                u_vals = sorted(int(v) for v in np.unique(gt))
                records.append(
                    {
                        "dataset": "urbansarfloods",
                        "event": ev,
                        "chip_id": chip_id,
                        "split": "test_ood",
                        "label_provenance": "hand-made",
                        "training_only": False,
                        "npz_path": str(chip_path.relative_to(data_dir)),
                        "sha256": _sha256_file(chip_path),
                        "window": [x0, y0, chip_size, chip_size],
                        "gt_unique_values": u_vals,
                        "pos_fraction": round(pos_frac, 6),
                    }
                )
                kept += 1

    payload = {
        "dataset": "urbansarfloods",
        "source": URBANSAR_ORIG_BASE,
        "license": "CC-BY-4.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "sampling_seed": seed,
        "windows_per_event": windows_per_event,
        "n_chips": len(records),
        "records": records,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2))
    return payload
