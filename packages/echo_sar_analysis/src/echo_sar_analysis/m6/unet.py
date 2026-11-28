"""Lightweight CPU-feasible PyTorch U-Net with MC-Dropout for SAR flood mapping (E12)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray

from echo_sar_analysis.validation.loeo import EventSample
from echo_sar_analysis.validation.metrics import compute_scene_metrics


class _DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout_p: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_p),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(x)
        return out


class SmallFloodUNet(nn.Module):
    """Compact 2-level U-Net (16 base channels) trainable on laptop CPU."""

    def __init__(self, in_channels: int = 2, base_ch: int = 16, dropout_p: float = 0.2) -> None:
        super().__init__()
        self.enc1 = _DoubleConv(in_channels, base_ch, dropout_p=dropout_p)
        self.enc2 = _DoubleConv(base_ch, base_ch * 2, dropout_p=dropout_p)
        self.bottleneck = _DoubleConv(base_ch * 2, base_ch * 4, dropout_p=dropout_p)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = _DoubleConv(base_ch * 4, base_ch * 2, dropout_p=dropout_p)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = _DoubleConv(base_ch * 2, base_ch, dropout_p=dropout_p)
        self.head = nn.Conv2d(base_ch, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        b = self.bottleneck(F.max_pool2d(e2, 2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        out: torch.Tensor = self.head(d1)
        return out


def _sample_to_tensor(
    sample: EventSample, patch_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize VV/VH dB to ~[-1, 1] and downsample/crop to patch_size for fast CPU training."""
    vv = np.nan_to_num(sample.vv_db, nan=-20.0)
    vh = np.nan_to_num(sample.vh_db, nan=-25.0)
    x_np = np.stack([(vv + 12.0) / 10.0, (vh + 18.0) / 10.0], axis=0).astype(np.float32)
    y_np = (sample.label_raw == 1).astype(np.float32)
    v_np = (sample.label_raw != -1).astype(np.float32)

    x_t = torch.from_numpy(x_np).unsqueeze(0)
    y_t = torch.from_numpy(y_np).unsqueeze(0).unsqueeze(0)
    v_t = torch.from_numpy(v_np).unsqueeze(0).unsqueeze(0)
    if x_t.shape[-1] != patch_size or x_t.shape[-2] != patch_size:
        x_t = F.interpolate(
            x_t, size=(patch_size, patch_size), mode="bilinear", align_corners=False
        )
        y_t = F.interpolate(y_t, size=(patch_size, patch_size), mode="nearest")
        v_t = F.interpolate(v_t, size=(patch_size, patch_size), mode="nearest")
    return x_t, y_t, v_t


def train_and_eval_unet_loeo(
    samples: list[EventSample],
    held_out_event: str = "Bolivia_demo",
    *,
    epochs: int = 12,
    lr: float = 3e-3,
    patch_size: int = 128,
    mc_passes: int = 6,
    seed: int = 42,
) -> dict[str, Any]:
    """Train SmallFloodUNet strictly on non-held-out events and evaluate on held_out_event."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_samples = [s for s in samples if s.event != held_out_event]
    test_samples = [s for s in samples if s.event == held_out_event]
    if not train_samples or not test_samples:
        raise ValueError(f"Need both train and held_out={held_out_event} samples.")

    t0 = time.perf_counter()
    model = SmallFloodUNet(in_channels=2, base_ch=16, dropout_p=0.2)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    xs, ys, vs = zip(
        *[_sample_to_tensor(s, patch_size=patch_size) for s in train_samples], strict=True
    )
    x_batch = torch.cat(xs, dim=0)
    y_batch = torch.cat(ys, dim=0)
    v_batch = torch.cat(vs, dim=0)

    model.train()
    losses: list[float] = []
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(x_batch)
        bce = F.binary_cross_entropy_with_logits(logits, y_batch, reduction="none")
        loss = (bce * v_batch).sum() / torch.clamp(v_batch.sum(), min=1.0)
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
        losses.append(round(float(loss.item()), 5))

    train_s = round(time.perf_counter() - t0, 3)

    # Evaluate on held-out event at full resolution with MC-dropout
    test_s = test_samples[0]
    probs_mc = predict_unet_mc(model, test_s, mc_passes=mc_passes)
    mean_prob = probs_mc.mean(axis=0)
    std_prob = probs_mc.std(axis=0)
    pred = mean_prob >= 0.5
    metrics = compute_scene_metrics(pred, test_s.label_raw)

    return {
        "held_out_event": held_out_event,
        "train_events": [s.event for s in train_samples],
        "epochs": epochs,
        "final_train_loss": losses[-1],
        "train_runtime_s": train_s,
        "test_metrics": metrics,
        "mean_prob": mean_prob,
        "mc_std": std_prob,
        "model": model,
    }


def predict_unet_mc(
    model: SmallFloodUNet,
    sample: EventSample,
    *,
    mc_passes: int = 6,
) -> NDArray[np.float32]:
    """Run MC-Dropout forward passes at full chip resolution (returns (K, H, W) probs)."""
    vv = np.nan_to_num(sample.vv_db, nan=-20.0)
    vh = np.nan_to_num(sample.vh_db, nan=-25.0)
    x_np = np.stack([(vv + 12.0) / 10.0, (vh + 18.0) / 10.0], axis=0).astype(np.float32)
    h, w = vv.shape
    # Pad to multiple of 4 for 2 max-pool layers
    ph = (4 - h % 4) % 4
    pw = (4 - w % 4) % 4
    x_t = torch.from_numpy(x_np).unsqueeze(0)
    if ph or pw:
        x_t = F.pad(x_t, (0, pw, 0, ph), mode="reflect")

    model.train()  # keep Dropout2d active for MC-dropout
    passes: list[NDArray[np.float32]] = []
    with torch.no_grad():
        for _ in range(mc_passes):
            prob = torch.sigmoid(model(x_t))[0, 0, :h, :w].cpu().numpy().astype(np.float32)
            passes.append(prob)
    return np.stack(passes, axis=0)
