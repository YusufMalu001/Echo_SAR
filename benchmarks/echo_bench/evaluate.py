"""Static offline evaluation script for ECHO-Bench v2.0.0."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

from echo_sar_analysis.validation.metrics import compute_pooled_event_metrics
from echo_sar_core.ingest.sen1floods11 import load_chip


def evaluate_prediction_dir(
    pred_dir: Path,
    *,
    manifest_path: Path = Path("manifests/v2/sen1floods11_hand_all.json"),
    data_dir: Path = Path("data"),
) -> dict[str, Any]:
    """Evaluate a directory of <chip_id>.tif or <chip_id>.npy predictions under M10 v2 Metric Policy."""
    manifest = json.loads(manifest_path.read_text())
    by_event: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    n_evaluated = 0

    for rec in manifest["records"]:
        cid = rec["chip_id"]
        tif_p = pred_dir / f"{cid}.tif"
        npy_p = pred_dir / f"{cid}.npy"
        if tif_p.exists():
            with rasterio.open(tif_p) as src:
                pred = src.read(1) > 0
        elif npy_p.exists():
            pred = np.load(npy_p) > 0
        else:
            continue
        _, _, lbl = load_chip(data_dir / rec["s1_path"], label_path=data_dir / rec["label_path"])
        assert lbl is not None
        by_event.setdefault(rec["event"], []).append((pred, lbl.astype(np.int64)))
        n_evaluated += 1

    per_event = {ev: compute_pooled_event_metrics(pairs) for ev, pairs in sorted(by_event.items())}
    mean_iou = float(np.mean([m["iou"] for m in per_event.values()])) if per_event else 0.0
    mean_f1 = float(np.mean([m["f1"] for m in per_event.values()])) if per_event else 0.0
    return {
        "n_chips_evaluated": n_evaluated,
        "n_events": len(per_event),
        "mean_event_iou": round(mean_iou, 4),
        "mean_event_f1": round(mean_f1, 4),
        "per_event": per_event,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ECHO-Bench offline evaluator")
    parser.add_argument("--pred-dir", type=Path, required=True, help="Directory of <chip_id>.tif/.npy predictions")
    parser.add_argument("--manifest", type=Path, default=Path("manifests/v2/sen1floods11_hand_all.json"))
    parser.add_argument("--out", type=Path, default=Path("benchmarks/echo_bench/eval_result.json"))
    args = parser.parse_args()
    res = evaluate_prediction_dir(args.pred_dir, manifest_path=args.manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "per_event"}, indent=2))


if __name__ == "__main__":
    main()
