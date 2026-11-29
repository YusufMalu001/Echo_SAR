"""Parameterized SAR corruptions at severity levels 1..5."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
CorruptionType = Literal[
    "speckle_enl",
    "radiometric_offset",
    "incidence_shift",
    "misregistration",
    "striping",
    "partial_nodata",
    "polarization_dropout",
]

CORRUPTION_TYPES: tuple[CorruptionType, ...] = (
    "speckle_enl",
    "radiometric_offset",
    "incidence_shift",
    "misregistration",
    "striping",
    "partial_nodata",
    "polarization_dropout",
)


def apply_sar_corruption(
    vv_db: FloatArray,
    vh_db: FloatArray,
    corruption: CorruptionType,
    *,
    severity: int = 1,
    seed: int = 42,
) -> tuple[FloatArray, FloatArray]:
    """Apply a parameterized SAR corruption at severity 1..5 to (VV, VH) dB arrays."""
    if severity < 1 or severity > 5:
        raise ValueError(f"Severity must be in 1..5, got {severity}")
    rng = np.random.default_rng(seed)
    vv = np.asarray(vv_db, dtype=np.float32).copy()
    vh = np.asarray(vh_db, dtype=np.float32).copy()
    idx = severity - 1

    if corruption == "speckle_enl":
        enls = (8.0, 4.0, 2.0, 1.5, 1.0)
        L = enls[idx]
        # Multiplicative Gamma(L, 1/L) speckle in linear power -> additive in dB
        n_vv = np.maximum(rng.gamma(shape=L, scale=1.0 / L, size=vv.shape), 1e-4)
        n_vh = np.maximum(rng.gamma(shape=L, scale=1.0 / L, size=vh.shape), 1e-4)
        vv = (vv + 10.0 * np.log10(n_vv)).astype(np.float32)
        vh = (vh + 10.0 * np.log10(n_vh)).astype(np.float32)

    elif corruption == "radiometric_offset":
        offsets = (1.0, 1.5, 2.0, 2.5, 3.0)
        sign = 1.0 if (seed % 2 == 0) else -1.0
        delta = np.float32(sign * offsets[idx])
        vv = (vv + delta).astype(np.float32)
        vh = (vh + delta).astype(np.float32)

    elif corruption == "incidence_shift":
        # Empirical backscatter roll-off ~ -0.25 dB/deg relative to 39 deg reference
        shifts_deg = (2.0, 4.0, 6.0, 8.0, 10.0)
        delta_db = np.float32(-0.25 * shifts_deg[idx])
        vv = (vv + delta_db).astype(np.float32)
        vh = (vh + np.float32(0.8 * delta_db)).astype(np.float32)

    elif corruption == "misregistration":
        px = (1, 2, 3, 4, 5)[idx]
        vv = np.roll(vv, shift=(px, px), axis=(0, 1)).astype(np.float32)
        vh = np.roll(vh, shift=(px, px), axis=(0, 1)).astype(np.float32)

    elif corruption == "striping":
        amps = (1.0, 2.0, 3.0, 4.0, 5.0)
        h, w = vv.shape
        yy = np.arange(h, dtype=np.float32)[:, None]
        stripe = (amps[idx] * np.sin(2.0 * np.pi * yy / 16.0)).astype(np.float32)
        vv = (vv + stripe).astype(np.float32)
        vh = (vh + stripe).astype(np.float32)

    elif corruption == "partial_nodata":
        fracs = (0.05, 0.10, 0.20, 0.30, 0.40)
        h, w = vv.shape
        n_cols = max(1, int(round(w * fracs[idx])))
        c0 = int(rng.integers(0, max(1, w - n_cols + 1)))
        vv[:, c0 : c0 + n_cols] = np.nan
        vh[:, c0 : c0 + n_cols] = np.nan

    elif corruption == "polarization_dropout":
        fracs = (0.20, 0.40, 0.60, 0.80, 1.00)
        drop = rng.random(vh.shape) < fracs[idx]
        vh[drop] = np.nan

    else:
        raise ValueError(f"Unknown corruption type: {corruption}")

    return vv, vh
