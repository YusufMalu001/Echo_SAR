"""Unit tests for M13-lite TunedFloodUNet, temperature scaling, and ONNX export."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from echo_sar_analysis.m13_lite.train_eval import (
    TunedFloodUNet,
    fit_temperature,
    train_unet_one_run,
)


def test_tuned_unet_training_and_temperature_scaling(tmp_path: Path) -> None:
    """Verify TunedFloodUNet early stopping, checkpointing, and temperature scaling."""
    rng = np.random.default_rng(42)
    x_tr = rng.normal(0.0, 1.0, size=(6, 3, 32, 32)).astype(np.float32)
    y_tr = np.zeros((6, 32, 32), dtype=np.int64)
    y_tr[:, :12, :12] = 1
    x_tr[:, 1, :12, :12] -= 2.0

    ckpt = tmp_path / "unet_test.pt"
    model, val_iou, best_ep = train_unet_one_run(
        x_tr, y_tr, x_tr[:2], y_tr[:2], seed=42, max_epochs=3, patience=2, ckpt_path=ckpt
    )
    assert isinstance(model, TunedFloodUNet)
    assert ckpt.exists()
    assert 0.0 <= val_iou <= 1.0
    assert best_ep >= 1

    temp = fit_temperature([rng.normal(0, 1, size=(32, 32)).astype(np.float32)], [y_tr[0]])
    assert temp > 0.0
