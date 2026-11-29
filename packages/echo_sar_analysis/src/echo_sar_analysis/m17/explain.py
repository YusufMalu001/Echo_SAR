"""M17 explainability: tree Shapley/permutation attribution, CNN Grad-CAM, sanity check, and deletion/insertion."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from scipy import stats

from echo_sar_analysis.m11.multiclass import FEATURE_NAMES, GBDTMultiClassFloodModel, MultiClassFloodUNet

FloatArray = NDArray[np.float32]


def compute_unet_gradcam(
    model: MultiClassFloodUNet,
    feat: FloatArray,
    *,
    target_class: int = 1,
) -> FloatArray:
    """Compute Grad-CAM spatial attribution map on MultiClassFloodUNet.enc2."""
    model.eval()
    mean = model._norm_mean.numpy()  # type: ignore[operator]
    std = model._norm_std.numpy()  # type: ignore[operator]
    x_np = ((feat - mean) / std).astype(np.float32)
    x_t = torch.from_numpy(x_np[None, ...])

    acts: list[torch.Tensor] = []
    grads: list[torch.Tensor] = []

    def _fwd_hook(_m: Any, _inp: Any, out: torch.Tensor) -> None:
        acts.append(out)
        out.register_hook(lambda g: grads.append(g))  # type: ignore[no-untyped-call]

    handle = model.enc2.register_forward_hook(_fwd_hook)
    try:
        model.zero_grad()
        logits = model(x_t)
        score = logits[0, target_class].sum()
        score.backward()
        act = acts[0].detach()[0]  # (C, H/2, W/2)
        grad = grads[0].detach()[0]
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((weights * act).sum(dim=0, keepdim=True).unsqueeze(0))
        cam_up = F.interpolate(cam, size=feat.shape[1:], mode="bilinear", align_corners=False)[0, 0]
        cam_np = cam_up.numpy().astype(np.float32)
        mx = float(np.max(cam_np))
        if mx > 1e-8:
            cam_np /= mx
        return cam_np
    finally:
        handle.remove()


def check_gradcam_weight_randomization_sanity(
    model: MultiClassFloodUNet,
    feat: FloatArray,
    *,
    target_class: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    """Adebayo et al. (2018) sanity check: randomizing weights must destroy attribution structure."""
    cam_trained = compute_unet_gradcam(model, feat, target_class=target_class).ravel()

    rand_model = copy.deepcopy(model)
    torch.manual_seed(seed + 999)
    for m in rand_model.modules():
        if isinstance(m, torch.nn.Conv2d):
            torch.nn.init.normal_(m.weight, mean=0.0, std=0.5)
            if m.bias is not None:
                torch.nn.init.zeros_(m.bias)

    cam_rand = compute_unet_gradcam(rand_model, feat, target_class=target_class).ravel()
    if np.std(cam_trained) < 1e-8 or np.std(cam_rand) < 1e-8:
        corr = 0.0
    else:
        corr = float(stats.spearmanr(cam_trained, cam_rand).statistic)
        if not np.isfinite(corr):
            corr = 0.0
    return {
        "spearman_corr_after_randomization": round(corr, 4),
        "sanity_passed": abs(corr) < 0.5,
    }


def deletion_insertion_curves(
    model: MultiClassFloodUNet,
    feat: FloatArray,
    attr_map: FloatArray,
    *,
    target_class: int = 1,
    n_steps: int = 11,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute deletion and insertion faithfulness curves vs. random masking baseline."""
    model.eval()
    mean = model._norm_mean.numpy()  # type: ignore[operator]
    std = model._norm_std.numpy()  # type: ignore[operator]
    x_norm = ((feat - mean) / std).astype(np.float32)

    h, w = attr_map.shape
    order_attr = np.argsort(attr_map.ravel())[::-1]
    rng = np.random.default_rng(seed)
    order_rand = rng.permutation(h * w)
    fracs = np.linspace(0.0, 1.0, n_steps)

    def _mean_prob(x_arr: NDArray[np.float32]) -> float:
        with torch.no_grad():
            probs = torch.softmax(model(torch.from_numpy(x_arr[None, ...])), dim=1)[0, target_class]
            return float(probs.mean())

    del_attr, del_rand, ins_attr = [], [], []
    for f in fracs:
        k = int(round(f * h * w))
        # Deletion: zero out top-k pixels in normalized space (= set to channel mean)
        x_da = x_norm.reshape(x_norm.shape[0], -1).copy()
        x_dr = x_da.copy()
        x_ia = np.zeros_like(x_da)
        if k > 0:
            x_da[:, order_attr[:k]] = 0.0
            x_dr[:, order_rand[:k]] = 0.0
            x_ia[:, order_attr[:k]] = x_da[:, order_attr[:k]] * 0.0 + x_norm.reshape(x_norm.shape[0], -1)[:, order_attr[:k]]
        del_attr.append(_mean_prob(x_da.reshape(x_norm.shape)))
        del_rand.append(_mean_prob(x_dr.reshape(x_norm.shape)))
        ins_attr.append(_mean_prob(x_ia.reshape(x_norm.shape)))

    return {
        "fractions": [round(float(x), 2) for x in fracs],
        "deletion_attr": [round(x, 4) for x in del_attr],
        "deletion_random": [round(x, 4) for x in del_rand],
        "insertion_attr": [round(x, 4) for x in ins_attr],
        "auc_deletion_attr": round(float(np.trapezoid(del_attr, fracs)), 4),
        "auc_deletion_random": round(float(np.trapezoid(del_rand, fracs)), 4),
        "auc_insertion_attr": round(float(np.trapezoid(ins_attr, fracs)), 4),
    }


def compute_tree_shap_approx(
    gbdt: GBDTMultiClassFloodModel,
    X_sample: NDArray[np.float32],
    *,
    n_samples: int = 120,
    seed: int = 42,
) -> list[dict[str, float | str]]:
    """Compute interventional marginal Shapley-style feature attributions for GBDT."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_sample), size=min(n_samples, len(X_sample)), replace=False)
    X_sub = X_sample[idx]
    base_probs = gbdt.clf.predict_proba(X_sub)[:, 1] if gbdt.clf.predict_proba(X_sub).shape[1] > 1 else np.zeros(len(X_sub))

    mean_vec = np.mean(X_sample, axis=0)
    out: list[dict[str, float | str]] = []
    for j, name in enumerate(FEATURE_NAMES):
        X_perm = X_sub.copy()
        X_perm[:, j] = mean_vec[j]
        p_perm = gbdt.clf.predict_proba(X_perm)[:, 1] if gbdt.clf.predict_proba(X_perm).shape[1] > 1 else np.zeros(len(X_sub))
        mean_abs_shap = float(np.mean(np.abs(base_probs - p_perm)))
        out.append({"feature": name, "mean_abs_shap": round(mean_abs_shap, 5)})
    out.sort(key=lambda r: float(r["mean_abs_shap"]), reverse=True)
    return out
