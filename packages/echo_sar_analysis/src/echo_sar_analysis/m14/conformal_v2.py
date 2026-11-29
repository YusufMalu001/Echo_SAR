"""M14 uncertainty & calibration methods verified against Tibshirani (2019), Gibbs & Candes (2021), and Angelopoulos (2024)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


def _conformal_quantile(scores: FloatArray, alpha: float) -> float:
    """Finite-sample split conformal quantile at level ceil((n+1)*(1-alpha))/n."""
    n = scores.size
    if n == 0:
        return 1.0
    q_level = min(1.0, max(0.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n)))
    return float(np.quantile(scores, q_level, method="higher"))


def split_conformal_calibrate(
    probs: NDArray[np.floating],
    labels: NDArray[np.integer],
    *,
    alpha: float = 0.10,
) -> float:
    """Calibrate split conformal nonconformity threshold q_hat on binary labels {0,1}."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(labels, dtype=np.int64)
    p_true = np.where(y == 1, p, 1.0 - p)
    scores = 1.0 - p_true
    return _conformal_quantile(scores, alpha)


def mondrian_conformal_calibrate(
    probs: NDArray[np.floating],
    labels: NDArray[np.integer],
    *,
    alpha: float = 0.10,
) -> tuple[float, float]:
    """Class-conditional (Mondrian) conformal quantiles (q_0, q_1)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(labels, dtype=np.int64)
    q0 = _conformal_quantile(1.0 - (1.0 - p[y == 0]), alpha) if np.any(y == 0) else 1.0
    q1 = _conformal_quantile(1.0 - p[y == 1], alpha) if np.any(y == 1) else 1.0
    return q0, q1


def conformal_predict_sets(
    probs: NDArray[np.floating],
    q0: float,
    q1: float | None = None,
) -> tuple[BoolArray, BoolArray, NDArray[np.int8]]:
    """Return (include_0, include_1, set_size) for given conformal quantile(s)."""
    q_one = q0 if q1 is None else q1
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    inc0 = p <= q0
    inc1 = (1.0 - p) <= q_one
    set_size = inc0.astype(np.int8) + inc1.astype(np.int8)
    return inc0, inc1, set_size


def eval_conformal_coverage(
    inc0: BoolArray,
    inc1: BoolArray,
    labels: NDArray[np.integer],
) -> tuple[float, float]:
    """Compute empirical coverage and mean set size."""
    y = np.asarray(labels, dtype=np.int64)
    covered = np.where(y == 1, inc1, inc0)
    size = inc0.astype(np.float64) + inc1.astype(np.float64)
    return float(np.mean(covered)), float(np.mean(size))


def weighted_conformal_calibrate(
    cal_features: NDArray[np.floating],
    cal_probs: NDArray[np.floating],
    cal_labels: NDArray[np.integer],
    tgt_features: NDArray[np.floating],
    *,
    alpha: float = 0.10,
    max_weight: float = 20.0,
    seed: int = 42,
) -> float:
    """Weighted Conformal Prediction under covariate shift (Tibshirani et al., 2019).

    Learns density ratio w(x) = p_tgt(x) / p_cal(x) via a logistic domain classifier.
    """
    X_cal = np.asarray(cal_features, dtype=np.float64)
    X_tgt = np.asarray(tgt_features, dtype=np.float64)
    X_dom = np.vstack([X_cal, X_tgt])
    y_dom = np.concatenate([np.zeros(len(X_cal)), np.ones(len(X_tgt))])

    clf = LogisticRegression(random_state=seed, max_iter=200)
    clf.fit(X_dom, y_dom)
    p_dom_cal = np.clip(clf.predict_proba(X_cal)[:, 1], 1e-3, 1.0 - 1e-3)
    ratio_scale = len(X_cal) / max(1, len(X_tgt))
    w_cal = np.clip((p_dom_cal / (1.0 - p_dom_cal)) * ratio_scale, 1.0 / max_weight, max_weight)

    p = np.clip(np.asarray(cal_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(cal_labels, dtype=np.int64)
    scores = 1.0 - np.where(y == 1, p, 1.0 - p)

    # Weighted quantile including infinite-weight test point w_test = mean(w_cal)
    w_test = float(np.mean(w_cal))
    order = np.argsort(scores)
    s_ord = scores[order]
    w_ord = w_cal[order]
    total_w = float(np.sum(w_ord)) + w_test
    cdf = np.cumsum(w_ord) / total_w
    idx = int(np.searchsorted(cdf, 1.0 - alpha, side="left"))
    if idx >= len(s_ord):
        return 1.0
    return float(s_ord[idx])


@dataclass
class AdaptiveConformalInference:
    """Adaptive Conformal Inference (Gibbs & Candes, 2021) for sequential shift."""

    alpha_target: float = 0.10
    gamma: float = 0.05
    alpha_t: float = 0.10

    def step(self, observed_error: float) -> float:
        """Update alpha_{t+1} = alpha_t + gamma * (alpha_target - err_t)."""
        self.alpha_t = float(
            np.clip(self.alpha_t + self.gamma * (self.alpha_target - observed_error), 0.005, 0.50)
        )
        return self.alpha_t


def crc_recall_calibrate(
    cal_probs: NDArray[np.floating],
    cal_labels: NDArray[np.integer],
    *,
    target_fnr: float = 0.10,
    n_grid: int = 200,
) -> float:
    """Conformal Risk Control (Angelopoulos et al., 2024) for bounded flood FNR (recall >= 1 - target_fnr)."""
    p = np.asarray(cal_probs, dtype=np.float64)
    y = np.asarray(cal_labels, dtype=np.int64)
    pos_probs = p[y == 1]
    n = pos_probs.size
    if n == 0:
        return 0.5
    lambdas = np.linspace(0.0, 1.0, n_grid)
    best_lam = 0.0
    for lam in lambdas:
        fnr_hat = float(np.mean(pos_probs < lam))
        ub = (n / (n + 1.0)) * fnr_hat + (1.0 / (n + 1.0))
        if ub <= target_fnr:
            best_lam = float(lam)
        else:
            break
    return best_lam


def binary_entropy(probs: NDArray[np.floating]) -> FloatArray:
    """Pixelwise binary Shannon entropy (nats)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    ent: FloatArray = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    return ent.astype(np.float64)


def risk_coverage_curve(
    probs: NDArray[np.floating],
    labels: NDArray[np.integer],
    uncertainty: NDArray[np.floating],
    *,
    n_points: int = 21,
) -> tuple[FloatArray, FloatArray, float]:
    """Compute selective prediction risk-coverage curve and AURC (Geifman & El-Yaniv, 2017)."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.int64).ravel()
    u = np.asarray(uncertainty, dtype=np.float64).ravel()
    err = ((p >= 0.5).astype(np.int64) != y).astype(np.float64)

    order = np.argsort(u, kind="mergesort")  # Least uncertain first
    err_sorted = err[order]
    n = err_sorted.size
    coverages = np.linspace(0.1, 1.0, n_points)
    risks = np.zeros(n_points, dtype=np.float64)
    for i, c in enumerate(coverages):
        k = max(1, int(np.floor(c * n)))
        risks[i] = float(np.mean(err_sorted[:k]))
    aurc = float(np.trapezoid(risks, coverages) / (coverages[-1] - coverages[0]))
    return coverages, risks, aurc
