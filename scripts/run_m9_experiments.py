"""Run M9 maritime CFAR vs. learned TinyShipDetectorNet, ONNX FP32/INT8, and cross-app suite."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from echo_sar_analysis.validation.stats import scene_bootstrap_ci
from echo_sar_core.detect.cross_app import run_cross_app_burn_scar_demo
from echo_sar_core.maritime.cfar import (
    ca_cfar,
    generate_synthetic_maritime_scene,
    two_param_cfar,
)
from echo_sar_core.maritime.learned import (
    export_and_benchmark_onnx,
    train_tiny_ship_detector,
)


def _prf(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float, float]:
    tp = float(np.count_nonzero(pred & truth))
    fp = float(np.count_nonzero(pred & (~truth)))
    fn = float(np.count_nonzero((~pred) & truth))
    p = tp / max(tp + fp, 1.0)
    r = tp / max(tp + fn, 1.0)
    f1 = (2 * p * r) / max(p + r, 1e-9)
    return round(p, 4), round(r, 4), round(f1, 4)


def main() -> None:
    train_scenes = [generate_synthetic_maritime_scene(seed=10 + i) for i in range(4)]
    test_scenes = [generate_synthetic_maritime_scene(seed=100 + i) for i in range(5)]

    model = train_tiny_ship_detector(train_scenes, epochs=18, seed=42)
    onnx_bench = export_and_benchmark_onnx(
        model,
        test_scenes[0]["intensity"],
        test_scenes[0]["gt_mask"],
        Path("data/processed/m9_onnx"),
    )

    import torch

    method_metrics: dict[str, dict[str, Any]] = {}
    for mname in ("ca_cfar", "two_param_cfar_kdist", "tiny_ship_net"):
        precs, recs, f1s = [], [], []
        for s in test_scenes:
            if mname == "ca_cfar":
                pred, _ = ca_cfar(s["intensity"], s["land_mask"])
            elif mname == "two_param_cfar_kdist":
                pred, _ = two_param_cfar(s["intensity"], s["land_mask"], clutter_model="k_dist")
            else:
                x = torch.from_numpy(np.log1p(s["intensity"]))[None, None, :, :]
                with torch.no_grad():
                    pred = (model(x)[0, 0].numpy() > 0.0) & (~s["land_mask"])
            p, r, f1 = _prf(pred, s["gt_mask"])
            precs.append(p)
            recs.append(r)
            f1s.append(f1)
        f1_m, f1_ci = scene_bootstrap_ci(f1s, seed=42)
        p_m, _ = scene_bootstrap_ci(precs, seed=42)
        r_m, _ = scene_bootstrap_ci(recs, seed=42)
        method_metrics[mname] = {
            "precision": round(p_m, 4),
            "recall": round(r_m, 4),
            "f1_mean": round(f1_m, 4),
            "f1_ci95": [round(f1_ci[0], 4), round(f1_ci[1], 4)],
        }

    # Sea-state sensitivity
    sea_rows = []
    for rough in (0.5, 1.0, 2.0, 3.5):
        s = generate_synthetic_maritime_scene(sea_state_roughness=rough, seed=77)
        pred, _ = two_param_cfar(s["intensity"], s["land_mask"], clutter_model="k_dist")
        p, r, f1 = _prf(pred, s["gt_mask"])
        sea_rows.append({"roughness": rough, "precision": p, "recall": r, "f1": f1})

    cross_app = run_cross_app_burn_scar_demo(seed=42)

    out_json = Path("docs/results/m9_summary.json")
    out_md = Path("docs/results/M9_RESULTS.md")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "synthetic": True,
        "maritime_methods": method_metrics,
        "sea_state": sea_rows,
        "onnx_edge": onnx_bench,
        "cross_app": cross_app,
    }
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# M9 Extension Results (`SYNTHETIC` Maritime & Cross-Application)",
        "",
        (
            "> All M9 quantitative metrics below are marked **SYNTHETIC** "
            "(K-distributed clutter + vessel/burn-scar simulation)."
        ),
        "",
        "## 1. Maritime Ship Detection (5 Test Scenes, 95% Bootstrap CI)",
        "| Method | Precision | Recall | F1 [95% CI] |",
        "|---|---|---|---|",
        *[
            f"| `{k}` | {v['precision']} | {v['recall']} | {v['f1_mean']} {v['f1_ci95']} |"
            for k, v in method_metrics.items()
        ],
        "",
        "## 2. Sea-State Sensitivity (`two_param_cfar`, K-dist)",
        "| Sea-State Roughness | Precision | Recall | F1 |",
        "|---|---|---|---|",
        *[f"| {r['roughness']} | {r['precision']} | {r['recall']} | {r['f1']} |" for r in sea_rows],
        "",
        "## 3. Edge Path: ONNX FP32 vs. INT8 (`onnxruntime` CPU)",
        "| Variant | Size (KB) | Latency (ms) | Peak Mem (MB) | F1 |",
        "|---|---|---|---|---|",
        *[
            f"| `{k}` | {v['size_kb']} | {v['latency_ms']} | {v['peak_mem_mb']} | {v['f1']} |"
            for k, v in onnx_bench.items()
        ],
        "",
        "## 4. Cross-Application Change Detection (Burn-Scar Canopy Loss)",
        f"- **IoU by Method**: `{cross_app['iou_by_method']}`",
        f"- **Transferred**: {', '.join(cross_app['transferred_components'])}",
        f"- **Adaptation Needed**: {cross_app['adaptation_needed']}",
        "",
    ]
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
