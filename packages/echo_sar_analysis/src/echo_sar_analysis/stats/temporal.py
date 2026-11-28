"""Temporal statistics: xarray stacks, robust median/MAD baselines, harmonic models, z-scores."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import xarray as xr
from numpy.typing import NDArray


def build_temporal_stack(
    arrays: list[NDArray[np.float32]],
    times: list[datetime],
    *,
    name: str = "vh_db",
) -> xr.DataArray:
    """Assemble a (time, y, x) xarray.DataArray stack for an AOI."""
    if len(arrays) != len(times) or len(arrays) < 2:
        raise ValueError("Need >= 2 matching arrays and timestamps.")
    data = np.stack(arrays, axis=0).astype(np.float32)
    t_coords = np.array([np.datetime64(t.replace(tzinfo=None)) for t in times])
    return xr.DataArray(
        data,
        dims=("time", "y", "x"),
        coords={
            "time": t_coords,
            "y": np.arange(data.shape[1]),
            "x": np.arange(data.shape[2]),
        },
        name=name,
    )


def compute_robust_baseline(stack: xr.DataArray) -> xr.Dataset:
    """Compute per-pixel median, MAD (1.4826x), and latest-frame anomaly z-scores."""
    med = stack.median(dim="time", skipna=True)
    abs_dev: xr.DataArray = abs(stack - med)
    mad = (1.4826 * abs_dev.median(dim="time", skipna=True)).clip(min=1e-4)
    z_scores = (stack - med) / mad
    return xr.Dataset({"median": med, "mad": mad, "z_score": z_scores})


def fit_harmonic_baseline(
    stack: xr.DataArray,
    *,
    period_days: float = 365.25,
) -> xr.Dataset:
    """Fit per-pixel harmonic seasonal model (b0 + b1*cos(wt) + b2*sin(wt)) & z-scores."""
    t_ns = stack.coords["time"].values.astype("datetime64[D]").astype(np.float64)
    t_days = t_ns - t_ns[0]
    omega = 2.0 * np.pi / period_days
    design = np.column_stack([np.ones_like(t_days), np.cos(omega * t_days), np.sin(omega * t_days)])

    vals = stack.values.astype(np.float64)  # (T, H, W)
    t_len, h, w = vals.shape
    flat = vals.reshape(t_len, h * w)
    # Least-squares across all pixels simultaneously
    beta, _, _, _ = np.linalg.lstsq(design, flat, rcond=None)
    fitted = (design @ beta).reshape(t_len, h, w)
    residuals = vals - fitted
    resid_std = np.maximum(np.std(residuals, axis=0, ddof=min(3, t_len - 1)), 1e-4)
    z_anom = (residuals / resid_std[None, :, :]).astype(np.float32)

    return xr.Dataset(
        {
            "fitted": (("time", "y", "x"), fitted.astype(np.float32)),
            "residual_std": (("y", "x"), resid_std.astype(np.float32)),
            "anomaly_z": (("time", "y", "x"), z_anom),
        },
        coords=stack.coords,
    )
