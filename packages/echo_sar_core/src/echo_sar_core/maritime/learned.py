"""Learned tiny ship detector + ONNX FP32/INT8 edge export & latency benchmark."""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray
from onnxruntime.quantization import QuantType, quantize_dynamic


class TinyShipDetectorNet(nn.Module):
    """Lightweight FCN/YOLO-style ship heatmap detector for CPU & ONNX edge deployment."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(x)
        return out


def train_tiny_ship_detector(
    train_scenes: list[dict[str, Any]],
    *,
    epochs: int = 15,
    seed: int = 42,
) -> TinyShipDetectorNet:
    """Train TinyShipDetectorNet on SAR intensity scenes."""
    torch.manual_seed(seed)
    model = TinyShipDetectorNet()
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)

    xs = torch.stack([torch.from_numpy(np.log1p(s["intensity"]))[None, :, :] for s in train_scenes])
    ys = torch.stack(
        [torch.from_numpy(s["gt_mask"].astype(np.float32))[None, :, :] for s in train_scenes]
    )

    model.train()
    pos_weight = torch.tensor([15.0])
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(xs)
        loss = F.binary_cross_entropy_with_logits(logits, ys, pos_weight=pos_weight)
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
    model.eval()
    return model


def export_and_benchmark_onnx(
    model: TinyShipDetectorNet,
    test_intensity: NDArray[np.float32],
    gt_mask: NDArray[np.bool_],
    out_dir: Path,
) -> dict[str, Any]:
    """Export TinyShipDetectorNet to ONNX FP32 + INT8 and benchmark latency, memory, & F1."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "ship_detector_fp32.onnx"
    int8_path = out_dir / "ship_detector_int8.onnx"

    x_np = np.log1p(test_intensity)[None, None, :, :].astype(np.float32)
    dummy = torch.from_numpy(x_np)
    torch.onnx.export(
        model,
        (dummy,),
        str(fp32_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {2: "h", 3: "w"}, "logits": {2: "h", 3: "w"}},
        opset_version=17,
    )
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)

    results: dict[str, Any] = {}
    for label, path in (("onnx_fp32", fp32_path), ("onnx_int8", int8_path)):
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        tracemalloc.start()
        t0 = time.perf_counter()
        logits = sess.run(["logits"], {"input": x_np})[0][0, 0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        pred = logits > 0.0
        tp = float(np.count_nonzero(pred & gt_mask))
        fp = float(np.count_nonzero(pred & (~gt_mask)))
        fn = float(np.count_nonzero((~pred) & gt_mask))
        prec = tp / max(tp + fp, 1.0)
        rec = tp / max(tp + fn, 1.0)
        f1 = (2 * prec * rec) / max(prec + rec, 1e-9)
        results[label] = {
            "path": str(path),
            "size_kb": round(path.stat().st_size / 1024.0, 2),
            "latency_ms": round(dt_ms, 2),
            "peak_mem_mb": round(peak_b / (1024 * 1024), 2),
            "f1": round(f1, 4),
        }
    return results
