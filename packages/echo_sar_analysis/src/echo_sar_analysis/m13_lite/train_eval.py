"""M13-lite tuned FloodUNet training, early stopping, temperature scaling, ONNX export, and evaluation."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, cast

import matplotlib
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray
from scipy import optimize
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from echo_sar_analysis.validation.metrics import compute_pooled_event_metrics
from echo_sar_analysis.validation.runner_v2 import load_sen1floods11_hand_samples
from echo_sar_analysis.validation.stats import holm_bonferroni, paired_wilcoxon
from echo_sar_analysis.validation.stats_v2 import event_bootstrap_ci
from echo_sar_core.detect.detectors import DetectorConfig, build_detector
from echo_sar_core.detect.postprocess import postprocess_flood_mask

HELD_OUT_EVENTS: tuple[str, ...] = ("Bolivia", "India", "Spain")
VAL_EVENT: str = "Ghana"
SEEDS: tuple[int, ...] = (42, 123, 456)
LABEL_FRACTIONS: tuple[float, ...] = (0.05, 0.25, 1.0)


class TunedFloodUNet(nn.Module):
    """3-level encoder-decoder U-Net with BatchNorm for (VV, VH, DEM) -> flood logit."""

    def __init__(self, in_channels: int = 3, base_ch: int = 16) -> None:
        super().__init__()
        self.enc1 = self._block(in_channels, base_ch)
        self.enc2 = self._block(base_ch, base_ch * 2)
        self.bottleneck = self._block(base_ch * 2, base_ch * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = self._block(base_ch * 6, base_ch * 2)
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = self._block(base_ch * 3, base_ch)
        self.head = nn.Conv2d(base_ch, 1, kernel_size=1)

    @staticmethod
    def _block(c_in: int, c_out: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        b = self.bottleneck(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return cast(torch.Tensor, self.head(d1))


def _prep_sample_tensor(vv_db: NDArray[np.float32], vh_db: NDArray[np.float32], dem: NDArray[np.float32] | None) -> NDArray[np.float32]:
    vv = (np.nan_to_num(vv_db, nan=-18.0) + 15.0) / 6.0
    vh = (np.nan_to_num(vh_db, nan=-25.0) + 22.0) / 6.0
    if dem is not None:
        d_raw = np.nan_to_num(dem, nan=0.0).astype(np.float32)
        d = ((d_raw - np.mean(d_raw)) / max(float(np.std(d_raw)), 10.0)).astype(np.float32)
    else:
        d = np.zeros_like(vv)
    return np.stack([vv, vh, d], axis=0).astype(np.float32)


def _augment_batch(x: torch.Tensor, y: torch.Tensor, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    if rng.random() < 0.5:
        x = torch.flip(x, dims=[-1])
        y = torch.flip(y, dims=[-1])
    if rng.random() < 0.5:
        x = torch.flip(x, dims=[-2])
        y = torch.flip(y, dims=[-2])
    k = int(rng.integers(0, 4))
    if k > 0:
        x = torch.rot90(x, k=k, dims=[-2, -1])
        y = torch.rot90(y, k=k, dims=[-2, -1])
    return x, y


def _ece_from_probs(probs: NDArray[np.float64], labels: NDArray[np.int64], n_bins: int = 10) -> float:
    valid = labels != -1
    p = probs[valid].ravel()
    y = (labels[valid] == 1).ravel().astype(np.float64)
    if p.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:], strict=True):
        m = (p >= b0) & (p < b1 if b1 < 1.0 else p <= b1)
        if np.any(m):
            ece += (np.sum(m) / p.size) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return round(float(ece), 4)


def fit_temperature(logits_list: list[NDArray[np.float32]], labels_list: list[NDArray[np.int64]]) -> float:
    """Fit scalar temperature T > 0 on validation logits by minimizing binary NLL."""
    lg_cat = np.concatenate([l[y != -1].ravel() for l, y in zip(logits_list, labels_list, strict=True)])
    y_cat = np.concatenate([(y[y != -1] == 1).ravel().astype(np.float64) for y in labels_list])
    if lg_cat.size == 0:
        return 1.0

    def _nll(log_t: float) -> float:
        t = np.exp(log_t)
        p = 1.0 / (1.0 + np.exp(-np.clip(lg_cat / t, -30.0, 30.0)))
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y_cat * np.log(p) + (1.0 - y_cat) * np.log(1.0 - p)))

    res = optimize.minimize_scalar(_nll, bounds=(-2.0, 2.5), method="bounded")
    return float(np.exp(res.x))


def train_unet_one_run(
    x_train: NDArray[np.float32],
    y_train: NDArray[np.int64],
    x_val: NDArray[np.float32],
    y_val: NDArray[np.int64],
    *,
    seed: int = 42,
    max_epochs: int = 16,
    patience: int = 4,
    batch_size: int = 16,
    ckpt_path: Path | None = None,
) -> tuple[TunedFloodUNet, float, int]:
    """Train TunedFloodUNet with augmentation, CosineAnnealingLR, and early stopping on VAL_EVENT."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TunedFloodUNet(in_channels=3, base_ch=16)

    if ckpt_path is not None and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        return model, float(state["best_val_iou"]), int(state["best_epoch"])

    ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

    best_val_iou = -1.0
    best_epoch = 0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    no_imp = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = _augment_batch(xb, yb, rng)
            opt.zero_grad()
            logits = model(xb)[:, 0]
            valid = yb != -1
            if not torch.any(valid):
                continue
            loss = F.binary_cross_entropy_with_logits(logits[valid], (yb[valid] == 1).float())
            loss.backward()  # type: ignore[no-untyped-call]
            opt.step()
        sched.step()

        # Early stopping on validation EVENT (pooled IoU)
        model.eval()
        with torch.no_grad():
            v_logits = model(torch.from_numpy(x_val))[:, 0].numpy()
        v_pred = v_logits >= 0.0
        pairs = [(v_pred[i], y_val[i]) for i in range(len(y_val))]
        val_iou = compute_pooled_event_metrics(pairs)["iou"]
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            best_epoch = ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_state)
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": best_state, "best_val_iou": best_val_iou, "best_epoch": best_epoch}, ckpt_path)
    return model, best_val_iou, best_epoch


def run_m13_lite_suite(
    *,
    out_dir: Path = Path("docs/results"),
    figures_dir: Path = Path("docs/figures"),
    ckpt_dir: Path = Path("data/checkpoints_m13_lite"),
) -> dict[str, Any]:
    """Run M13-lite: TunedFloodUNet (3 seeds x 3 label fracs) vs static_db on 3 held-out events."""
    cfg_hash = hashlib.sha256(f"m13_lite_{HELD_OUT_EVENTS}_{SEEDS}_{LABEL_FRACTIONS}".encode()).hexdigest()[:10]
    s11 = load_sen1floods11_hand_samples()

    train_pool = [s for s in s11 if s.event not in (*HELD_OUT_EVENTS, VAL_EVENT)]
    val_pool = [s for s in s11 if s.event == VAL_EVENT]
    test_by_ev = {ev: [s for s in s11 if s.event == ev] for ev in HELD_OUT_EVENTS}

    # Precompute 128x128 (4x4 strided) tensors for fast Tier A CPU training
    def _to_128(samples: list[Any]) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        xs = [_prep_sample_tensor(s.vv_db[::4, ::4], s.vh_db[::4, ::4], s.dem[::4, ::4] if s.dem is not None else None) for s in samples]
        ys = [s.label_raw[::4, ::4].astype(np.int64) for s in samples]
        return np.stack(xs, axis=0), np.stack(ys, axis=0)

    x_tr_full, y_tr_full = _to_128(train_pool)
    x_val, y_val = _to_128(val_pool)

    # 1. Classical baseline (static_db) on the 3 held-out events with identical post-processing & metrics
    det_static = build_detector(DetectorConfig(method="static_db", seed=42))
    classical_ev: dict[str, float] = {}
    classical_ece: dict[str, float] = {}
    for ev in HELD_OUT_EVENTS:
        pairs = []
        probs_e, lbls_e = [], []
        for s in test_by_ev[ev]:
            valid = (s.label_raw != -1) & np.isfinite(s.vv_db) & np.isfinite(s.vh_db)
            out = det_static.detect(s.vv_db, s.vh_db, valid)
            clean, _ = postprocess_flood_mask(out.mask)
            pairs.append((clean, s.label_raw))
            probs_e.append(out.confidence.astype(np.float64))
            lbls_e.append(s.label_raw.astype(np.int64))
        classical_ev[ev] = compute_pooled_event_metrics(pairs)["iou"]
        classical_ece[ev] = _ece_from_probs(np.concatenate([p.ravel() for p in probs_e]), np.concatenate([l.ravel() for l in lbls_e]))

    # 2. TunedFloodUNet across 3 label fractions x 3 seeds
    unet_results: dict[str, Any] = {}
    best_model_100: TunedFloodUNet | None = None
    best_val_100 = -1.0

    for frac in LABEL_FRACTIONS:
        frac_key = f"{int(frac * 100)}pct"
        seed_rows: list[dict[str, Any]] = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            n_pick = max(4, int(round(frac * len(x_tr_full))))
            pick = sorted(rng.choice(len(x_tr_full), size=n_pick, replace=False).tolist())
            ckpt = ckpt_dir / f"unet_{frac_key}_seed{seed}.pt"
            model, val_iou, best_ep = train_unet_one_run(
                x_tr_full[pick],
                y_tr_full[pick],
                x_val,
                y_val,
                seed=seed,
                ckpt_path=ckpt,
            )
            if frac == 1.0 and val_iou > best_val_100:
                best_val_100 = val_iou
                best_model_100 = model

            # Fit temperature T on validation event Ghana
            model.eval()
            with torch.no_grad():
                v_lg = model(torch.from_numpy(x_val))[:, 0].numpy()
            temp = fit_temperature([v_lg[i] for i in range(len(v_lg))], [y_val[i] for i in range(len(y_val))])

            ev_ious: dict[str, float] = {}
            ece_before, ece_after = [], []
            for ev in HELD_OUT_EVENTS:
                pairs = []
                p_bef, p_aft, lbls = [], [], []
                for s in test_by_ev[ev]:
                    xt = _prep_sample_tensor(s.vv_db, s.vh_db, s.dem)
                    with torch.no_grad():
                        lg = model(torch.from_numpy(xt[None, ...]))[0, 0].numpy()
                    pr_b = 1.0 / (1.0 + np.exp(-np.clip(lg, -25.0, 25.0)))
                    pr_a = 1.0 / (1.0 + np.exp(-np.clip(lg / temp, -25.0, 25.0)))
                    valid = (s.label_raw != -1) & np.isfinite(s.vv_db) & np.isfinite(s.vh_db)
                    clean, _ = postprocess_flood_mask((pr_b >= 0.5) & valid)
                    pairs.append((clean, s.label_raw))
                    p_bef.append(pr_b.ravel())
                    p_aft.append(pr_a.ravel())
                    lbls.append(s.label_raw.ravel())
                ev_ious[ev] = compute_pooled_event_metrics(pairs)["iou"]
                ece_before.append(_ece_from_probs(np.concatenate(p_bef), np.concatenate(lbls)))
                ece_after.append(_ece_from_probs(np.concatenate(p_aft), np.concatenate(lbls)))

            mean_test_iou = float(np.mean(list(ev_ious.values())))
            seed_rows.append(
                {
                    "seed": seed,
                    "n_train_chips": n_pick,
                    "best_epoch": best_ep,
                    "val_event_iou": round(val_iou, 4),
                    "held_out_ious": ev_ious,
                    "mean_held_out_iou": round(mean_test_iou, 4),
                    "gen_gap": round(val_iou - mean_test_iou, 4),
                    "temperature": round(temp, 4),
                    "ece_before": round(float(np.mean(ece_before)), 4),
                    "ece_after": round(float(np.mean(ece_after)), 4),
                }
            )

        # Aggregate across 3 seeds
        mean_by_ev = {
            ev: round(float(np.mean([r["held_out_ious"][ev] for r in seed_rows])), 4) for ev in HELD_OUT_EVENTS
        }
        std_by_ev = {
            ev: round(float(np.std([r["held_out_ious"][ev] for r in seed_rows])), 4) for ev in HELD_OUT_EVENTS
        }
        ev_vals = np.array([mean_by_ev[ev] for ev in HELD_OUT_EVENTS])
        m_ci, ci_95 = event_bootstrap_ci(ev_vals, seed=42)
        unet_results[frac_key] = {
            "mean_held_out_iou": round(m_ci, 4),
            "event_ci_95": [round(ci_95[0], 4), round(ci_95[1], 4)],
            "seed_std_mean": round(float(np.std([r["mean_held_out_iou"] for r in seed_rows])), 4),
            "mean_by_event": mean_by_ev,
            "std_by_event": std_by_ev,
            "mean_gen_gap": round(float(np.mean([r["gen_gap"] for r in seed_rows])), 4),
            "mean_ece_before": round(float(np.mean([r["ece_before"] for r in seed_rows])), 4),
            "mean_ece_after": round(float(np.mean([r["ece_after"] for r in seed_rows])), 4),
            "seeds": seed_rows,
        }

    # 3. Holm-corrected paired test (100% TunedFloodUNet vs static_db across 3 held-out events)
    u_100_evs = np.array([unet_results["100pct"]["mean_by_event"][ev] for ev in HELD_OUT_EVENTS])
    c_evs = np.array([classical_ev[ev] for ev in HELD_OUT_EVENTS])
    w_res = paired_wilcoxon(u_100_evs, c_evs)
    p_holm = holm_bonferroni([w_res["p_value"]])[0]
    winner = (
        ("TunedFloodUNet" if float(np.mean(u_100_evs)) > float(np.mean(c_evs)) else "static_db")
        if p_holm < 0.05
        else "no reliable difference"
    )

    # 4. ONNX Export + CPU Latency Benchmark for best 100% TunedFloodUNet
    onnx_path = out_dir / "m13_lite_unet.onnx"
    assert best_model_100 is not None
    best_model_100.eval()
    dummy = torch.randn(1, 3, 512, 512)
    torch.onnx.export(
        best_model_100,
        (dummy,),
        str(onnx_path),
        input_names=["sar_dem"],
        output_names=["flood_logits"],
        opset_version=17,
    )
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp_np = np.random.default_rng(42).normal(size=(1, 3, 512, 512)).astype(np.float32)
    sess.run(None, {"sar_dem": inp_np})  # warmup
    lats = []
    for _ in range(5):
        t0 = time.perf_counter()
        sess.run(None, {"sar_dem": inp_np})
        lats.append((time.perf_counter() - t0) * 1000.0)

    # 5. Summary Figure
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig_p = figures_dir / f"m13_lite_learning_and_gap_{cfg_hash}.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=150)
    fracs_pct = [5, 25, 100]
    u_means = [unet_results[f"{f}pct"]["mean_held_out_iou"] for f in fracs_pct]
    u_stds = [unet_results[f"{f}pct"]["seed_std_mean"] for f in fracs_pct]
    ax1.errorbar(fracs_pct, u_means, yerr=u_stds, marker="o", capsize=4, label="TunedFloodUNet (3 seeds)")
    ax1.axhline(float(np.mean(c_evs)), color="black", linestyle="--", label=f"static_db ({np.mean(c_evs):.3f})")
    ax1.set_xlabel("Training Labels (%)")
    ax1.set_ylabel("Mean Held-Out Event IoU")
    ax1.set_title("Label Efficiency (5%, 25%, 100%)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.25)

    ev_x = np.arange(len(HELD_OUT_EVENTS))
    ax2.bar(ev_x - 0.18, c_evs, width=0.35, label="static_db")
    ax2.bar(ev_x + 0.18, u_100_evs, width=0.35, yerr=[unet_results["100pct"]["std_by_event"][e] for e in HELD_OUT_EVENTS], capsize=4, label="TunedFloodUNet (100%)")
    ax2.set_xticks(ev_x)
    ax2.set_xticklabels(HELD_OUT_EVENTS)
    ax2.set_ylabel("Held-Out Event IoU")
    ax2.set_title(f"Held-Out Events ({winner})")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.25)
    fig.suptitle(f"Sen1Floods11 | M13-lite (Val=Ghana, Test=Bolivia,India,Spain) | N=3 events [cfg:{cfg_hash}]", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_p)
    plt.close(fig)

    summary = {
        "config_hash": cfg_hash,
        "foundation_model_note": "TerraMind-1.0-small/base (apache-2.0) verified on HuggingFace; skipped because host is CPU-only (CUDA unavailable). Ran Steps 2 & 4 per M13-lite Rule 1.",
        "held_out_events": list(HELD_OUT_EVENTS),
        "val_event": VAL_EVENT,
        "loeo_scope_note": "Full 11-event LOEO dropped for compute; evaluated 3 pre-registered held-out events (Bolivia, India, Spain) with Ghana as validation early-stopping event.",
        "classical_static_db": {
            "by_event": classical_ev,
            "mean_iou": round(float(np.mean(c_evs)), 4),
            "ece_by_event": classical_ece,
        },
        "tuned_unet": unet_results,
        "comparison": {
            "wilcoxon_p": w_res["p_value"],
            "p_holm": round(p_holm, 6),
            "winner": winner,
        },
        "onnx_export": {
            "path": str(onnx_path),
            "size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
            "cpu_512x512_mean_ms": round(float(np.mean(lats)), 2),
        },
        "figure": str(fig_p),
    }
    (out_dir / "m13_lite_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
