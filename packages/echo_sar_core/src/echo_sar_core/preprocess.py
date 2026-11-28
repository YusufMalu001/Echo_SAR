"""Interchangeable SAR preprocessing backends (HyP3 RTC, SNAP GPT, From-Scratch NumPy)."""

from __future__ import annotations

import shutil
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

import hyp3_sdk
import numpy as np
import rasterio
from numpy.typing import NDArray

from echo_sar_core.errors import EchoSarError
from echo_sar_core.schemas import ProcessedScene
from echo_sar_core.speckle import (
    SpeckleMethod,
    apply_speckle_filter,
    db_to_linear,
    estimate_enl,
    linear_to_db,
)

FloatArray = NDArray[np.float32]


class Preprocessor(ABC):
    """Abstract interface for SAR preprocessing backends producing ProcessedScene."""

    backend_name: Literal["sen1floods11_default", "hyp3_rtc", "snap_rtc", "core_sigma0"]

    @abstractmethod
    def process(
        self,
        input_path: Path,
        output_dir: Path,
        *,
        speckle_filter: SpeckleMethod = "refined_lee",
        window_size: int = 5,
        clip_db_range: tuple[float, float] = (-35.0, 5.0),
    ) -> ProcessedScene:
        """Process input SAR scene into a calibrated COG + ProcessedScene contract."""


def _write_processed_cog(
    out_path: Path,
    vv_lin: FloatArray,
    vh_lin: FloatArray,
    vv_db: FloatArray,
    vh_db: FloatArray,
    inc_angle: FloatArray,
    valid_mask: NDArray[np.uint8],
    *,
    crs: Any,
    transform: Any,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=vv_lin.shape[0],
        width=vv_lin.shape[1],
        count=6,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=np.nan,
        compress="DEFLATE",
        tiled=True,
    ) as dst:
        dst.write(vv_lin, 1)
        dst.write(vh_lin, 2)
        dst.write(vv_db, 3)
        dst.write(vh_db, 4)
        dst.write(inc_angle, 5)
        dst.write(valid_mask.astype(np.float32), 6)
        for idx, name in enumerate(
            ["VV_linear", "VH_linear", "VV_db", "VH_db", "incidence_angle", "valid_mask"], start=1
        ):
            dst.set_band_description(idx, name)


class FromScratchNumpyPreprocessor(Preprocessor):
    """Backend C: Explicit NumPy path for already-calibrated GRD chips (e.g., Sen1Floods11)."""

    backend_name: Literal["sen1floods11_default", "hyp3_rtc", "snap_rtc", "core_sigma0"] = (
        "core_sigma0"
    )

    def process(
        self,
        input_path: Path,
        output_dir: Path,
        *,
        speckle_filter: SpeckleMethod = "refined_lee",
        window_size: int = 5,
        clip_db_range: tuple[float, float] = (-35.0, 5.0),
    ) -> ProcessedScene:
        with rasterio.open(input_path) as src:
            raw = src.read().astype(np.float32)
            crs = src.crs
            transform = src.transform
            res_m = (
                abs(float(src.res[0])) * 111320.0 if str(crs) == "EPSG:4326" else abs(src.res[0])
            )

        if raw.shape[0] < 2:
            raise EchoSarError(
                f"Expected >=2 bands (VV, VH) in {input_path.name}, got {raw.shape[0]}",
                remediation="Provide a dual-pol VV+VH GeoTIFF.",
            )

        vv_raw_db = raw[0]
        vh_raw_db = raw[1]
        valid = np.isfinite(vv_raw_db) & np.isfinite(vh_raw_db)

        vv_clipped = np.clip(np.nan_to_num(vv_raw_db, nan=clip_db_range[0]), *clip_db_range)
        vh_clipped = np.clip(np.nan_to_num(vh_raw_db, nan=clip_db_range[0]), *clip_db_range)

        vv_lin = db_to_linear(vv_clipped)
        vh_lin = db_to_linear(vh_clipped)

        vv_filt = apply_speckle_filter(vv_lin, method=speckle_filter, window_size=window_size)
        vh_filt = apply_speckle_filter(vh_lin, method=speckle_filter, window_size=window_size)

        vv_db_out = np.where(valid, linear_to_db(vv_filt), np.nan).astype(np.float32)
        vh_db_out = np.where(valid, linear_to_db(vh_filt), np.nan).astype(np.float32)
        inc_angle = np.full_like(vv_filt, 39.0, dtype=np.float32)

        out_cog = output_dir / f"{input_path.stem}_processed_{self.backend_name}.tif"
        _write_processed_cog(
            out_cog,
            vv_filt,
            vh_filt,
            vv_db_out,
            vh_db_out,
            inc_angle,
            valid.astype(np.uint8),
            crs=crs,
            transform=transform,
        )

        enl = estimate_enl(vh_filt, mask=valid)
        return ProcessedScene(
            manifest_id=input_path.stem,
            preprocessing_path=self.backend_name,
            speckle_filter=speckle_filter,
            window_size=window_size,
            crs=str(crs),
            resolution_m=round(res_m, 2),
            bands=["VV_linear", "VH_linear", "VV_db", "VH_db", "incidence_angle", "valid_mask"],
            cog_path=str(out_cog),
            enl_estimate=round(enl, 3) if np.isfinite(enl) else None,
        )


class HyP3RTCPreprocessor(Preprocessor):
    """Backend A: ASF HyP3 GAMMA RTC backend using hyp3_sdk with local caching."""

    backend_name = "hyp3_rtc"

    def __init__(self, cache_dir: Path | None = None, client: Any | None = None) -> None:
        self.cache_dir = cache_dir
        self.client = client

    def build_rtc_options(self, granule: str) -> dict[str, Any]:
        """Return verified hyp3_sdk.HyP3.submit_rtc_job options."""
        return {
            "granule": granule,
            "radiometry": "gamma0",
            "resolution": 10,
            "scale": "power",
            "dem_name": "copernicus",
            "include_inc_map": True,
            "speckle_filter": False,
        }

    def process(
        self,
        input_path: Path,
        output_dir: Path,
        *,
        speckle_filter: SpeckleMethod = "refined_lee",
        window_size: int = 5,
        clip_db_range: tuple[float, float] = (-35.0, 5.0),
    ) -> ProcessedScene:
        """Process cached HyP3 RTC GeoTIFF or submit/monitor job via hyp3_sdk."""
        granule = input_path.stem
        cached = (self.cache_dir / f"{granule}_hyp3_rtc.tif") if self.cache_dir else None
        if cached is not None and cached.exists():
            source_path = cached
        elif input_path.exists() and input_path.suffix.lower() in (".tif", ".tiff"):
            # Local pre-fetched GeoTIFF fallback when running offline without Earthdata creds
            source_path = input_path
        else:
            client = self.client or hyp3_sdk.HyP3()
            opts = self.build_rtc_options(granule)
            batch = client.submit_rtc_job(**opts)
            batch = client.watch(batch)
            downloaded = batch.download_files(output_dir)
            source_path = Path(downloaded[0])

        delegate = FromScratchNumpyPreprocessor()
        delegate.backend_name = self.backend_name
        return delegate.process(
            source_path,
            output_dir,
            speckle_filter=speckle_filter,
            window_size=window_size,
            clip_db_range=clip_db_range,
        )


class SNAPGPTPreprocessor(Preprocessor):
    """Backend B: ESA SNAP GPT graph XML generator and Docker/CLI runner."""

    backend_name = "snap_rtc"

    @staticmethod
    def is_available() -> bool:
        """Return True if local SNAP `gpt` binary is on PATH."""
        return shutil.which("gpt") is not None

    @staticmethod
    def build_graph_xml(input_path: Path, output_path: Path) -> str:
        """Generate SNAP GPT XML graph: Orbit -> ThermalNoise -> Cal -> TF -> TC -> dB."""
        return f"""<graph id="EchoSarRtcGraph">
  <version>1.0</version>
  <node id="Read">
    <operator>Read</operator>
    <parameters><file>{input_path}</file></parameters>
  </node>
  <node id="Apply-Orbit-File">
    <operator>Apply-Orbit-File</operator>
    <sources><sourceProduct refid="Read"/></sources>
    <parameters><orbitType>Sentinel Precise (Auto Download)</orbitType></parameters>
  </node>
  <node id="ThermalNoiseRemoval">
    <operator>ThermalNoiseRemoval</operator>
    <sources><sourceProduct refid="Apply-Orbit-File"/></sources>
    <parameters><removeThermalNoise>true</removeThermalNoise></parameters>
  </node>
  <node id="Calibration">
    <operator>Calibration</operator>
    <sources><sourceProduct refid="ThermalNoiseRemoval"/></sources>
    <parameters><outputSigmaBand>true</outputSigmaBand><outputBetaBand>true</outputBetaBand></parameters>
  </node>
  <node id="Terrain-Flattening">
    <operator>Terrain-Flattening</operator>
    <sources><sourceProduct refid="Calibration"/></sources>
    <parameters><demName>Copernicus 30m Global DEM</demName></parameters>
  </node>
  <node id="Terrain-Correction">
    <operator>Terrain-Correction</operator>
    <sources><sourceProduct refid="Terrain-Flattening"/></sources>
    <parameters>
      <demName>Copernicus 30m Global DEM</demName>
      <pixelSpacingInMeter>10.0</pixelSpacingInMeter>
    </parameters>
  </node>
  <node id="LinearToFromdB">
    <operator>LinearToFromdB</operator>
    <sources><sourceProduct refid="Terrain-Correction"/></sources>
  </node>
  <node id="Write">
    <operator>Write</operator>
    <sources><sourceProduct refid="LinearToFromdB"/></sources>
    <parameters><file>{output_path}</file><formatName>GeoTIFF</formatName></parameters>
  </node>
</graph>"""

    def process(
        self,
        input_path: Path,
        output_dir: Path,
        *,
        speckle_filter: SpeckleMethod = "refined_lee",
        window_size: int = 5,
        clip_db_range: tuple[float, float] = (-35.0, 5.0),
    ) -> ProcessedScene:
        output_dir.mkdir(parents=True, exist_ok=True)
        graph_path = output_dir / f"{input_path.stem}_snap_graph.xml"
        gpt_out = output_dir / f"{input_path.stem}_snap_rtc.tif"
        graph_path.write_text(self.build_graph_xml(input_path, gpt_out), encoding="utf-8")

        if not self.is_available():
            raise EchoSarError(
                f"SNAP GPT (`gpt`) is not available; wrote graph XML to {graph_path} and skipped.",
                remediation="Install ESA SNAP or run inside the SNAP Docker container.",
            )

        subprocess.run(["gpt", str(graph_path)], check=True)
        delegate = FromScratchNumpyPreprocessor()
        delegate.backend_name = self.backend_name
        return delegate.process(
            gpt_out,
            output_dir,
            speckle_filter=speckle_filter,
            window_size=window_size,
            clip_db_range=clip_db_range,
        )
