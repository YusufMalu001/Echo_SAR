"""M11 multi-class flood models: physics feature stack, GBDT baseline, and MultiClassFloodUNet."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray
from scipy.ndimage import uniform_filter
from sklearn.ensemble import HistGradientBoostingClassifier  # type: ignore[import-untyped]

from echo_sar_core.detect.coherence import compute_coherence_loss
from echo_sar_core.detect.taxonomy import FloodClass

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]

FEATURE_NAMES: tuple[str, ...] = (
    "vv_post_db",
    "vh_post_db",
    "vh_minus_vv_db",
    "delta_vv_db",
    "delta_vh_db",
    "local_std_vv",
    "local_std_vh",
    "dem_m",
    "wc_veg",
    "wc_urban",
    "coh_pre",
    "coh_post",
    "coh_loss",
)


def extract_physics_features(
    vv_post_db: FloatArray,
    vh_post_db: FloatArray,
    *,
    pre_vv_db: FloatArray | None = None,
    pre_vh_db: FloatArray | None = None,
    dem_m: FloatArray | None = None,
    worldcover: NDArray[np.int_] | None = None,
    coh_pre: FloatArray | None = None,
    coh_post: FloatArray | None = None,
) -> FloatArray:
    """Build (C, H, W) physics feature tensor matching FEATURE_NAMES."""
    h, w = vv_post_db.shape
    vv = np.nan_to_num(vv_post_db, nan=-20.0).astype(np.float32)
    vh = np.nan_to_num(vh_post_db, nan=-25.0).astype(np.float32)
    vh_vv = (vh - vv).astype(np.float32)

    p_vv = np.nan_to_num(pre_vv_db, nan=-20.0).astype(np.float32) if pre_vv_db is not None else vv
    p_vh = np.nan_to_num(pre_vh_db, nan=-25.0).astype(np.float32) if pre_vh_db is not None else vh
    d_vv = (vv - p_vv).astype(np.float32)
    d_vh = (vh - p_vh).astype(np.float32)

    # Local 5x5 standard deviation texture
    std_vv = np.sqrt(
        np.maximum(uniform_filter(vv**2, size=5) - uniform_filter(vv, size=5) ** 2, 0.0)
    ).astype(np.float32)
    std_vh = np.sqrt(
        np.maximum(uniform_filter(vh**2, size=5) - uniform_filter(vh, size=5) ** 2, 0.0)
    ).astype(np.float32)

    dem = np.nan_to_num(dem_m, nan=0.0).astype(np.float32) if dem_m is not None else np.zeros((h, w), dtype=np.float32)
    if worldcover is not None:
        wc_veg = np.isin(worldcover, [10, 20, 30, 40, 90, 95]).astype(np.float32)
        wc_urb = (worldcover == 50).astype(np.float32)
    else:
        wc_veg = np.zeros((h, w), dtype=np.float32)
        wc_urb = np.zeros((h, w), dtype=np.float32)

    if coh_pre is not None and coh_post is not None:
        cf = compute_coherence_loss(coh_pre, coh_post)
        c_pre, c_post, c_loss = cf.coh_pre_pre, cf.coh_pre_post, cf.coh_loss
    else:
        c_pre = np.zeros((h, w), dtype=np.float32)
        c_post = np.zeros((h, w), dtype=np.float32)
        c_loss = np.zeros((h, w), dtype=np.float32)

    return np.stack(
        [vv, vh, vh_vv, d_vv, d_vh, std_vv, std_vh, dem, wc_veg, wc_urb, c_pre, c_post, c_loss],
        axis=0,
    ).astype(np.float32)


@dataclass
class GBDTMultiClassFloodModel:
    """Interpretable HistGradientBoostingClassifier on hand-crafted physics features."""

    seed: int = 42
    max_iter: int = 80
    max_depth: int = 6
    feature_indices: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        self.clf = HistGradientBoostingClassifier(
            max_iter=self.max_iter,
            max_depth=self.max_depth,
            random_state=self.seed,
        )

    def fit(
        self,
        features_list: list[FloatArray],
        labels_list: list[NDArray[np.int_]],
        *,
        max_pixels_per_chip: int = 6000,
    ) -> GBDTMultiClassFloodModel:
        rng = np.random.default_rng(self.seed)
        xs: list[NDArray[np.float32]] = []
        ys: list[NDArray[np.int64]] = []
        for feat, lbl in zip(features_list, labels_list, strict=True):
            c_idx = list(self.feature_indices) if self.feature_indices is not None else list(range(feat.shape[0]))
            valid = lbl != int(FloodClass.IGNORE)
            vy, vx = np.nonzero(valid)
            if vy.size == 0:
                continue
            if vy.size > max_pixels_per_chip:
                pick = rng.choice(vy.size, size=max_pixels_per_chip, replace=False)
                vy, vx = vy[pick], vx[pick]
            x_sub = feat[c_idx][:, vy, vx].T
            y_sub = lbl[vy, vx].astype(np.int64)
            xs.append(x_sub)
            ys.append(y_sub)
        X = np.concatenate(xs, axis=0)
        y = np.concatenate(ys, axis=0)
        self.clf.fit(X, y)
        return self

    def predict(self, feat: FloatArray) -> NDArray[np.int64]:
        c_idx = list(self.feature_indices) if self.feature_indices is not None else list(range(feat.shape[0]))
        _, h, w = feat.shape
        X = feat[c_idx].reshape(len(c_idx), -1).T
        pred = self.clf.predict(X).reshape(h, w).astype(np.int64)
        return cast(NDArray[np.int64], pred)


class MultiClassFloodUNet(nn.Module):
    """Lightweight 5-class U-Net taking the same physics feature channels as input."""

    def __init__(self, in_channels: int = 13, n_classes: int = 5, base_ch: int = 16) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, base_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.MaxPool2d(2)
        self.enc2 = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec = nn.Sequential(
            nn.Conv2d(base_ch * 3, base_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch, n_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        d1 = self.up(e2)
        return cast(torch.Tensor, self.dec(torch.cat([d1, e1], dim=1)))


def train_multiclass_unet(
    features_list: list[FloatArray],
    labels_list: list[NDArray[np.int_]],
    *,
    epochs: int = 8,
    lr: float = 1e-3,
    seed: int = 42,
) -> MultiClassFloodUNet:
    """Train MultiClassFloodUNet on CPU/GPU (Tier A/B) with ignore_index=-1."""
    torch.manual_seed(seed)
    in_ch = features_list[0].shape[0]
    model = MultiClassFloodUNet(in_channels=in_ch, n_classes=5, base_ch=16)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-1)

    # Compute per-channel normalization stats
    mean = np.mean([np.mean(f, axis=(1, 2)) for f in features_list], axis=0)[:, None, None]
    std = np.maximum(np.mean([np.std(f, axis=(1, 2)) for f in features_list], axis=0), 1e-3)[:, None, None]
    model.register_buffer("_norm_mean", torch.from_numpy(mean.astype(np.float32)))
    model.register_buffer("_norm_std", torch.from_numpy(std.astype(np.float32)))

    model.train()
    for _ in range(epochs):
        for feat, lbl in zip(features_list, labels_list, strict=True):
            # Downsample 2x if >256 for fast Tier A CPU training
            x_np = ((feat - mean) / std).astype(np.float32)
            x_t = torch.from_numpy(x_np[None, ...])
            y_t = torch.from_numpy(lbl[None, ...].astype(np.int64))
            opt.zero_grad()
            logits = model(x_t)
            loss = loss_fn(logits, y_t)
            loss.backward()
            opt.step()
    return model


def predict_multiclass_unet(model: MultiClassFloodUNet, feat: FloatArray) -> NDArray[np.int64]:
    """Predict 5-class map with MultiClassFloodUNet."""
    model.eval()
    mean = model._norm_mean.numpy()  # type: ignore[operator]
    std = model._norm_std.numpy()  # type: ignore[operator]
    x_np = ((feat - mean) / std).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.from_numpy(x_np[None, ...]))
        pred = torch.argmax(logits, dim=1)[0].numpy().astype(np.int64)
    return pred


def compute_multiclass_iou_f1(
    preds: list[NDArray[np.int_]],
    targets: list[NDArray[np.int_]],
    *,
    classes: tuple[int, ...] = (1, 2, 3, 4),
) -> dict[str, dict[str, float]]:
    """Compute pooled per-class IoU and F1 across a list of chips."""
    res: dict[str, dict[str, float]] = {}
    for c in classes:
        tp = fp = fn = 0.0
        for p, t in zip(preds, targets, strict=True):
            valid = t != int(FloodClass.IGNORE)
            pm = (p == c) & valid
            tm = (t == c) & valid
            tp += float(np.count_nonzero(pm & tm))
            fp += float(np.count_nonzero(pm & (~tm)))
            fn += float(np.count_nonzero((~pm) & tm))
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else float("nan")
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else float("nan")
        res[str(c)] = {
            "iou": round(iou, 4) if np.isfinite(iou) else float("nan"),
            "f1": round(f1, 4) if np.isfinite(f1) else float("nan"),
            "support_px": float(tp + fn),
        }
    return res
