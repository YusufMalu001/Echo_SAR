"""ChangeDetector interface and 11 SAR flood/change detection algorithms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field
from scipy import stats

from echo_sar_core.detect.thresholding import (
    distribution_fit_threshold,
    hsba_threshold,
    kittler_illingworth_threshold,
    log_ratio,
    otsu_threshold,
)
from echo_sar_core.speckle import db_to_linear

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]

DetectorMethod = Literal[
    "static_db",
    "otsu",
    "kittler_illingworth",
    "hsba",
    "dist_fit",
    "log_ratio_otsu",
    "log_ratio_ki",
    "gamma_glrt_cfar",
    "gmm_mrf",
    "timeseries_z",
    "timeseries_student_t",
]


class DetectorConfig(BaseModel):
    """Hyperparameter configuration for any ChangeDetector."""

    method: DetectorMethod = "hsba"
    vh_thresh_db: float = -20.5
    looks: float = 4.4
    pfa: float = Field(default=1e-3, gt=0.0, lt=0.5)
    mrf_beta: float = 1.0
    mrf_iters: int = 4
    z_thresh: float = -2.5
    min_tile_px: int = 32
    min_ashman_d: float = 2.0
    morph_kernel_size: int = 3
    min_mapping_unit_px: int = 9
    fill_holes: bool = True
    seed: int = 42


@dataclass(frozen=True)
class DetectorOutput:
    """Raw output from a ChangeDetector before post-processing/serialization."""

    score: FloatArray
    mask: BoolArray
    confidence: FloatArray
    parameters: dict[str, Any]


def _sigmoid_confidence(margin: NDArray[np.float64], scale: float = 2.0) -> FloatArray:
    x = np.clip(margin / max(scale, 1e-4), -20.0, 20.0)
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


class ChangeDetector(ABC):
    """Abstract base class for all ECHO-SAR flood & change detectors."""

    name: str

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()

    @abstractmethod
    def detect(
        self,
        post_vv_db: FloatArray,
        post_vh_db: FloatArray,
        valid_mask: BoolArray,
        *,
        pre_vv_db: FloatArray | None = None,
        pre_vh_db: FloatArray | None = None,
        stack_vh_db: NDArray[np.float32] | None = None,
    ) -> DetectorOutput:
        """Run detection and return score, binary mask, and per-pixel confidence."""


class StaticThresholdDetector(ChangeDetector):
    name = "static_db"

    def detect(
        self,
        post_vv_db: FloatArray,
        post_vh_db: FloatArray,
        valid_mask: BoolArray,
        *,
        pre_vv_db: FloatArray | None = None,
        pre_vh_db: FloatArray | None = None,
        stack_vh_db: NDArray[np.float32] | None = None,
    ) -> DetectorOutput:
        t = self.config.vh_thresh_db
        score = (-post_vh_db).astype(np.float32)
        mask = valid_mask & (post_vh_db <= t)
        conf = _sigmoid_confidence((t - post_vh_db).astype(np.float64))
        return DetectorOutput(score=score, mask=mask, confidence=conf, parameters={"thresh_db": t})


class OtsuDetector(ChangeDetector):
    name = "otsu"

    def detect(
        self,
        post_vv_db: FloatArray,
        post_vh_db: FloatArray,
        valid_mask: BoolArray,
        *,
        pre_vv_db: FloatArray | None = None,
        pre_vh_db: FloatArray | None = None,
        stack_vh_db: NDArray[np.float32] | None = None,
    ) -> DetectorOutput:
        t = otsu_threshold(post_vh_db, valid=valid_mask)
        mask = valid_mask & (post_vh_db <= t)
        conf = _sigmoid_confidence((t - post_vh_db).astype(np.float64))
        return DetectorOutput(
            score=(-post_vh_db).astype(np.float32),
            mask=mask,
            confidence=conf,
            parameters={"thresh_db": round(t, 4)},
        )


class KittlerIllingworthDetector(ChangeDetector):
    name = "kittler_illingworth"

    def detect(
        self,
        post_vv_db: FloatArray,
        post_vh_db: FloatArray,
        valid_mask: BoolArray,
        *,
        pre_vv_db: FloatArray | None = None,
        pre_vh_db: FloatArray | None = None,
        stack_vh_db: NDArray[np.float32] | None = None,
    ) -> DetectorOutput:
        t = kittler_illingworth_threshold(post_vh_db, valid=valid_mask)
        mask = valid_mask & (post_vh_db <= t)
        conf = _sigmoid_confidence((t - post_vh_db).astype(np.float64))
        return DetectorOutput(
            score=(-post_vh_db).astype(np.float32),
            mask=mask,
            confidence=conf,
            parameters={"thresh_db": round(t, 4)},
        )


class HSBADetector(ChangeDetector):
    name = "hsba"

    def detect(
        self,
        post_vv_db: FloatArray,
        post_vh_db: FloatArray,
        valid_mask: BoolArray,
        *,
        pre_vv_db: FloatArray | None = None,
        pre_vh_db: FloatArray | None = None,
        stack_vh_db: NDArray[np.float32] | None = None,
    ) -> DetectorOutput:
        t = hsba_threshold(
            post_vh_db,
            valid=valid_mask,
            min_tile_px=self.config.min_tile_px,
            min_ashman_d=self.config.min_ashman_d,
        )
        mask = valid_mask & (post_vh_db <= t)
        conf = _sigmoid_confidence((t - post_vh_db).astype(np.float64))
        return DetectorOutput(
            score=(-post_vh_db).astype(np.float32),
            mask=mask,
            confidence=conf,
            parameters={"thresh_db": round(t, 4)},
        )


class DistributionFitDetector(ChangeDetector):
    name = "dist_fit"

    def detect(
        self,
        post_vv_db: FloatArray,
        post_vh_db: FloatArray,
        valid_mask: BoolArray,
        *,
        pre_vv_db: FloatArray | None = None,
        pre_vh_db: FloatArray | None = None,
        stack_vh_db: NDArray[np.float32] | None = None,
    ) -> DetectorOutput:
        t = distribution_fit_threshold(post_vh_db, valid=valid_mask)
        mask = valid_mask & (post_vh_db <= t)
        conf = _sigmoid_confidence((t - post_vh_db).astype(np.float64))
        return DetectorOutput(
            score=(-post_vh_db).astype(np.float32),
            mask=mask,
            confidence=conf,
            parameters={"thresh_db": round(t, 4)},
        )


class LogRatioThresholdDetector(ChangeDetector):
    """Bi-temporal log-ratio change detector with Otsu or Kittler-Illingworth."""

    def __init__(self, config: DetectorConfig | None = None, *, use_ki: bool = False) -> None:
        super().__init__(config)
        self.use_ki = use_ki
        self.name = "log_ratio_ki" if use_ki else "log_ratio_otsu"

    def detect(
        self,
        post_vv_db: FloatArray,
        post_vh_db: FloatArray,
        valid_mask: BoolArray,
        *,
        pre_vv_db: FloatArray | None = None,
        pre_vh_db: FloatArray | None = None,
        stack_vh_db: NDArray[np.float32] | None = None,
    ) -> DetectorOutput:
        if pre_vh_db is None:
            raise ValueError(f"{self.name} requires pre_vh_db.")
        lr = log_ratio(db_to_linear(pre_vh_db), db_to_linear(post_vh_db))
        t = (
            kittler_illingworth_threshold(lr, valid=valid_mask)
            if self.use_ki
            else otsu_threshold(lr, valid=valid_mask)
        )
        # Flood causes backscatter drop -> lr <= threshold (and negative)
        t_eff = min(t, -1.0)
        mask = valid_mask & (lr <= t_eff)
        conf = _sigmoid_confidence((t_eff - lr).astype(np.float64))
        return DetectorOutput(
            score=(-lr).astype(np.float32),
            mask=mask,
            confidence=conf,
            parameters={"thresh_lr_db": round(t_eff, 4)},
        )


class GammaGLRTCFARDetector(ChangeDetector):
    """Gamma Likelihood Ratio Test with chi-square CFAR false-alarm threshold."""

    name = "gamma_glrt_cfar"

    def detect(
        self,
        post_vv_db: FloatArray,
        post_vh_db: FloatArray,
        valid_mask: BoolArray,
        *,
        pre_vv_db: FloatArray | None = None,
        pre_vh_db: FloatArray | None = None,
        stack_vh_db: NDArray[np.float32] | None = None,
    ) -> DetectorOutput:
        if pre_vh_db is None:
            raise ValueError("gamma_glrt_cfar requires pre_vh_db.")
        i1 = np.clip(db_to_linear(pre_vh_db).astype(np.float64), 1e-6, None)
        i2 = np.clip(db_to_linear(post_vh_db).astype(np.float64), 1e-6, None)
        looks = self.config.looks
        # -2 ln Lambda = 2 * L * (2 * ln((I1 + I2)/2) - ln(I1) - ln(I2))
        glrt = 2.0 * looks * (2.0 * np.log(0.5 * (i1 + i2)) - np.log(i1) - np.log(i2))
        cfar_thresh = float(stats.chi2.ppf(1.0 - self.config.pfa, df=1))
        drop = i2 < i1
        mask = valid_mask & drop & (glrt >= cfar_thresh)
        conf = _sigmoid_confidence(np.where(drop, glrt - cfar_thresh, -cfar_thresh), scale=3.0)
        return DetectorOutput(
            score=np.where(drop, glrt, 0.0).astype(np.float32),
            mask=mask,
            confidence=conf,
            parameters={"cfar_thresh": round(cfar_thresh, 4), "pfa": self.config.pfa},
        )


class GMMMRFDetector(ChangeDetector):
    """Unsupervised 2-component GMM + ICM Markov Random Field spatial smoothing."""

    name = "gmm_mrf"

    def detect(
        self,
        post_vv_db: FloatArray,
        post_vh_db: FloatArray,
        valid_mask: BoolArray,
        *,
        pre_vv_db: FloatArray | None = None,
        pre_vh_db: FloatArray | None = None,
        stack_vh_db: NDArray[np.float32] | None = None,
    ) -> DetectorOutput:
        feats = [post_vv_db.astype(np.float64), post_vh_db.astype(np.float64)]
        if pre_vh_db is not None:
            feats.append((post_vh_db - pre_vh_db).astype(np.float64))
        x = np.stack(feats, axis=-1)  # (H, W, D)
        h, w, d = x.shape
        flat = x.reshape(-1, d)
        v_flat = valid_mask.ravel()
        obs = flat[v_flat]
        if obs.shape[0] < 16:
            return DetectorOutput(
                score=np.zeros((h, w), dtype=np.float32),
                mask=np.zeros((h, w), dtype=bool),
                confidence=np.zeros((h, w), dtype=np.float32),
                parameters={"mrf_beta": self.config.mrf_beta, "skipped": "insufficient_valid_px"},
            )

        # Initialize 2 clusters by VH quantile
        vh_obs = obs[:, 1]
        c0 = obs[vh_obs <= np.percentile(vh_obs, 25)].mean(axis=0)
        c1 = obs[vh_obs >= np.percentile(vh_obs, 75)].mean(axis=0)
        v0 = np.maximum(obs[vh_obs <= np.percentile(vh_obs, 25)].var(axis=0), 0.25)
        v1 = np.maximum(obs[vh_obs >= np.percentile(vh_obs, 75)].var(axis=0), 0.25)

        # Diagonal-covariance EM (8 iterations)
        for _ in range(8):
            ll0 = -0.5 * np.sum(((obs - c0) ** 2) / v0 + np.log(v0), axis=1)
            ll1 = -0.5 * np.sum(((obs - c1) ** 2) / v1 + np.log(v1), axis=1)
            p0 = 1.0 / (1.0 + np.exp(np.clip(ll1 - ll0, -20.0, 20.0)))
            w0 = np.maximum(p0[:, None], 1e-4)
            w1 = np.maximum((1.0 - p0)[:, None], 1e-4)
            c0 = np.sum(w0 * obs, axis=0) / np.sum(w0)
            c1 = np.sum(w1 * obs, axis=0) / np.sum(w1)
            v0 = np.maximum(np.sum(w0 * (obs - c0) ** 2, axis=0) / np.sum(w0), 0.25)
            v1 = np.maximum(np.sum(w1 * (obs - c1) ** 2, axis=0) / np.sum(w1), 0.25)

        if c0[1] > c1[1]:  # ensure cluster 0 is water (lower VH)
            c0, c1 = c1, c0
            v0, v1 = v1, v0

        u0 = 0.5 * np.sum(((x - c0) ** 2) / v0 + np.log(v0), axis=-1)
        u1 = 0.5 * np.sum(((x - c1) ** 2) / v1 + np.log(v1), axis=-1)
        labels = (u0 < u1).astype(np.int32)  # 1 = water, 0 = land

        # ICM MRF spatial smoothing
        beta = self.config.mrf_beta
        for _ in range(self.config.mrf_iters):
            pad = np.pad(labels, 1, mode="edge")
            neigh_water = pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]
            e_water = u0 - beta * neigh_water
            e_land = u1 - beta * (4 - neigh_water)
            labels = (e_water < e_land).astype(np.int32)

        mask = valid_mask & (labels == 1)
        conf = _sigmoid_confidence(u1 - u0, scale=2.0)
        return DetectorOutput(
            score=(u1 - u0).astype(np.float32),
            mask=mask,
            confidence=conf,
            parameters={"mrf_beta": beta, "water_vh_mean": round(float(c0[1]), 3)},
        )


class TimeSeriesAnomalyDetector(ChangeDetector):
    """Per-pixel anomaly vs. multi-temporal baseline (robust z-score or Student-t)."""

    def __init__(self, config: DetectorConfig | None = None, *, student_t: bool = False) -> None:
        super().__init__(config)
        self.student_t = student_t
        self.name = "timeseries_student_t" if student_t else "timeseries_z"

    def detect(
        self,
        post_vv_db: FloatArray,
        post_vh_db: FloatArray,
        valid_mask: BoolArray,
        *,
        pre_vv_db: FloatArray | None = None,
        pre_vh_db: FloatArray | None = None,
        stack_vh_db: NDArray[np.float32] | None = None,
    ) -> DetectorOutput:
        if stack_vh_db is None or stack_vh_db.shape[0] < 2:
            raise ValueError(f"{self.name} requires stack_vh_db with T >= 2 baseline frames.")

        if self.student_t:
            df = max(stack_vh_db.shape[0] - 1, 1)
            mu = np.median(stack_vh_db, axis=0)
            mad = np.maximum(1.4826 * np.median(np.abs(stack_vh_db - mu), axis=0), 0.25)
            t_stat = (post_vh_db - mu) / (mad * np.sqrt(1.0 + 1.0 / stack_vh_db.shape[0]))
            p_one_sided = stats.t.cdf(t_stat, df=df)
            mask = valid_mask & (p_one_sided <= self.config.pfa * 10.0) & (t_stat < 0)
            conf = (1.0 - p_one_sided).astype(np.float32)
            return DetectorOutput(
                score=(-t_stat).astype(np.float32),
                mask=mask,
                confidence=conf,
                parameters={"df": df, "p_thresh": self.config.pfa * 10.0},
            )

        med = np.median(stack_vh_db, axis=0)
        mad = np.maximum(1.4826 * np.median(np.abs(stack_vh_db - med), axis=0), 0.25)
        z = (post_vh_db - med) / mad
        mask = valid_mask & (z <= self.config.z_thresh)
        conf = _sigmoid_confidence((self.config.z_thresh - z).astype(np.float64))
        return DetectorOutput(
            score=(-z).astype(np.float32),
            mask=mask,
            confidence=conf,
            parameters={"z_thresh": self.config.z_thresh},
        )


def build_detector(config: DetectorConfig) -> ChangeDetector:
    """Instantiate a ChangeDetector from DetectorConfig."""
    m = config.method
    if m == "static_db":
        return StaticThresholdDetector(config)
    if m == "otsu":
        return OtsuDetector(config)
    if m == "kittler_illingworth":
        return KittlerIllingworthDetector(config)
    if m == "hsba":
        return HSBADetector(config)
    if m == "dist_fit":
        return DistributionFitDetector(config)
    if m == "log_ratio_otsu":
        return LogRatioThresholdDetector(config, use_ki=False)
    if m == "log_ratio_ki":
        return LogRatioThresholdDetector(config, use_ki=True)
    if m == "gamma_glrt_cfar":
        return GammaGLRTCFARDetector(config)
    if m == "gmm_mrf":
        return GMMMRFDetector(config)
    if m == "timeseries_z":
        return TimeSeriesAnomalyDetector(config, student_t=False)
    if m == "timeseries_student_t":
        return TimeSeriesAnomalyDetector(config, student_t=True)
    raise ValueError(f"Unknown detector method: {m}")
