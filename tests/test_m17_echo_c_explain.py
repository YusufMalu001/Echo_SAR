"""Unit tests for M17 ECHO-C corruptions (severities 1-5), Grad-CAM sanity check, and faithfulness."""

from __future__ import annotations

import numpy as np
import pytest

from echo_c import CORRUPTION_TYPES, apply_sar_corruption
from echo_sar_analysis.m11.multiclass import (
    GBDTMultiClassFloodModel,
    extract_physics_features,
    train_multiclass_unet,
)
from echo_sar_analysis.m17.explain import (
    check_gradcam_weight_randomization_sanity,
    compute_tree_shap_approx,
    compute_unet_gradcam,
    deletion_insertion_curves,
)
from echo_sar_core.detect.taxonomy import FloodClass


@pytest.mark.parametrize("corruption", CORRUPTION_TYPES)
def test_echo_c_all_corruptions_severities(corruption: str) -> None:
    """Verify every ECHO-C corruption runs across severities 1..5 and alters inputs."""
    rng = np.random.default_rng(42)
    vv = rng.normal(-12.0, 2.0, size=(32, 32)).astype(np.float32)
    vh = rng.normal(-18.0, 2.0, size=(32, 32)).astype(np.float32)

    for sev in (1, 2, 3, 4, 5):
        vv_c, vh_c = apply_sar_corruption(vv, vh, corruption, severity=sev, seed=42)  # type: ignore[arg-type]
        assert vv_c.shape == vv.shape and vh_c.shape == vh.shape
        assert not (np.array_equal(vv_c, vv) and np.array_equal(vh_c, vh))

    with pytest.raises(ValueError):
        apply_sar_corruption(vv, vh, corruption, severity=6)  # type: ignore[arg-type]


def test_gradcam_sanity_check_and_tree_shap() -> None:
    """Verify Grad-CAM weight-randomization sanity check, deletion/insertion, and tree SHAP."""
    rng = np.random.default_rng(42)
    vv = rng.normal(-11.0, 1.5, size=(32, 32)).astype(np.float32)
    vh = rng.normal(-17.0, 1.5, size=(32, 32)).astype(np.float32)
    lbl = np.zeros((32, 32), dtype=np.int64)
    vv[:14, :14] = -22.0
    vh[:14, :14] = -28.0
    lbl[:14, :14] = int(FloodClass.OPEN_FLOOD_WATER)

    feat = extract_physics_features(vv, vh)
    unet = train_multiclass_unet([feat], [lbl], epochs=5, seed=42)
    cam = compute_unet_gradcam(unet, feat, target_class=1)
    assert cam.shape == (32, 32)
    assert float(cam.max()) <= 1.0 + 1e-5

    sanity = check_gradcam_weight_randomization_sanity(unet, feat, target_class=1, seed=42)
    assert sanity["sanity_passed"] is True

    curves = deletion_insertion_curves(unet, feat, cam, target_class=1, seed=42)
    assert len(curves["deletion_attr"]) == 11

    gbdt = GBDTMultiClassFloodModel(seed=42, max_iter=15).fit([feat], [lbl])
    X = feat.reshape(feat.shape[0], -1).T
    shap_rows = compute_tree_shap_approx(gbdt, X, n_samples=50, seed=42)
    assert len(shap_rows) == feat.shape[0]
