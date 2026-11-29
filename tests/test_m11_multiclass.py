"""Unit and integration tests for M11 taxonomy, bright-flood CFAR, coherence, and multi-class models."""

from __future__ import annotations

import numpy as np

from echo_sar_analysis.m11.multiclass import (
    FEATURE_NAMES,
    GBDTMultiClassFloodModel,
    compute_multiclass_iou_f1,
    extract_physics_features,
    predict_multiclass_unet,
    train_multiclass_unet,
)
from echo_sar_core.detect.bright_flood import detect_bright_floods
from echo_sar_core.detect.coherence import build_hyp3_insar_job_spec, compute_coherence_loss
from echo_sar_core.detect.taxonomy import (
    FloodClass,
    map_kuro_siwo_to_taxonomy,
    map_sen1floods11_to_taxonomy,
    map_urbansarfloods_to_taxonomy,
)


def test_taxonomy_mappings_and_lossiness() -> None:
    """Verify dataset-to-taxonomy mapping and lossiness flags."""
    lbl = np.array([[-1, 0, 1, 1]], dtype=np.int64)
    jrc = np.array([[0, 0, 0, 1]], dtype=np.int64)
    wc = np.array([[0, 40, 10, 80]], dtype=np.int16)
    res_s11 = map_sen1floods11_to_taxonomy(lbl, jrc_perm=jrc, worldcover=wc)
    assert res_s11.is_lossy
    assert res_s11.labels[0, 0] == int(FloodClass.IGNORE)
    assert res_s11.labels[0, 1] == int(FloodClass.NON_FLOOD)
    assert res_s11.labels[0, 2] == int(FloodClass.FLOODED_VEGETATION)
    assert res_s11.labels[0, 3] == int(FloodClass.PERMANENT_WATER)

    ks = np.array([[0, 1, 2, 2]], dtype=np.int64)
    val = np.array([[True, True, True, False]])
    res_ks = map_kuro_siwo_to_taxonomy(ks, val)
    assert res_ks.labels[0, 1] == int(FloodClass.PERMANENT_WATER)
    assert res_ks.labels[0, 2] == int(FloodClass.OPEN_FLOOD_WATER)
    assert res_ks.labels[0, 3] == int(FloodClass.IGNORE)

    usf = np.array([[0.0, 1.0, 2.0]], dtype=np.float32)
    res_usf = map_urbansarfloods_to_taxonomy(usf)
    assert res_usf.labels[0, 1] == int(FloodClass.OPEN_FLOOD_WATER)
    assert res_usf.labels[0, 2] == int(FloodClass.FLOODED_URBAN)


def test_bright_flood_cfar_and_coherence() -> None:
    """Verify increase-in-backscatter CFAR and coherence loss computation."""
    pre_vv = np.full((32, 32), -12.0, dtype=np.float32)
    pre_vh = np.full((32, 32), -18.0, dtype=np.float32)
    post_vv = pre_vv.copy()
    post_vh = pre_vh.copy()
    post_vv[:10, :10] = -4.0  # +8 dB corner reflection in urban
    post_vh[20:, 20:] = -10.0  # +8 dB double bounce in vegetation
    wc = np.full((32, 32), 40, dtype=np.int16)
    wc[:10, :10] = 50  # Built-up
    valid = np.ones((32, 32), dtype=bool)

    out = detect_bright_floods(post_vv, post_vh, pre_vv, pre_vh, valid, worldcover=wc)
    assert np.all(out["flooded_urban"][:10, :10])
    assert np.all(out["flooded_vegetation"][20:, 20:])

    coh = compute_coherence_loss(
        np.full((16, 16), 0.7, dtype=np.float32),
        np.full((16, 16), 0.2, dtype=np.float32),
    )
    assert np.allclose(coh.coh_loss, 0.5)
    spec = build_hyp3_insar_job_spec("S1A_REF", "S1A_SEC")
    assert spec["provider"] == "ASF HyP3"


def test_multiclass_gbdt_and_unet_pipeline() -> None:
    """Verify physics feature extraction, GBDT, and MultiClassFloodUNet end-to-end."""
    rng = np.random.default_rng(42)
    vv = rng.normal(-12.0, 1.5, size=(32, 32)).astype(np.float32)
    vh = rng.normal(-18.0, 1.5, size=(32, 32)).astype(np.float32)
    lbl = np.zeros((32, 32), dtype=np.int64)
    vv[:12, :12] = -22.0
    lbl[:12, :12] = int(FloodClass.OPEN_FLOOD_WATER)
    vv[16:28, 16:28] = -3.0
    lbl[16:28, 16:28] = int(FloodClass.FLOODED_URBAN)

    feat = extract_physics_features(
        vv,
        vh,
        pre_vv_db=np.full((32, 32), -12.0, dtype=np.float32),
        pre_vh_db=np.full((32, 32), -18.0, dtype=np.float32),
        worldcover=np.where(lbl == 3, 50, 40).astype(np.int16),
    )
    assert feat.shape == (len(FEATURE_NAMES), 32, 32)

    gbdt = GBDTMultiClassFloodModel(seed=42, max_iter=20).fit([feat], [lbl])
    pred_g = gbdt.predict(feat)
    m_g = compute_multiclass_iou_f1([pred_g], [lbl], classes=(1, 3))
    assert m_g["1"]["iou"] > 0.7
    assert m_g["3"]["iou"] > 0.7

    unet = train_multiclass_unet([feat], [lbl], epochs=3, seed=42)
    pred_u = predict_multiclass_unet(unet, feat)
    assert pred_u.shape == (32, 32)
