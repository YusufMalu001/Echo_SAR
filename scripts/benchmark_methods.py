"""Runtime and peak memory benchmarks across methods and scene sizes."""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path

import numpy as np

from echo_sar_core.detect.detectors import DetectorConfig, DetectorMethod, build_detector

SIZES = (64, 256, 512)
METHODS: tuple[DetectorMethod, ...] = (
    "static_db",
    "otsu",
    "kittler_illingworth",
    "hsba",
    "dist_fit",
    "log_ratio_otsu",
    "gamma_glrt_cfar",
    "gmm_mrf",
)


def main() -> None:
    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []

    for sz in SIZES:
        vh = rng.normal(-14.0, 2.0, size=(sz, sz)).astype(np.float32)
        vh[sz // 4 : sz // 2, sz // 4 : sz // 2] = -23.0
        vv = (vh + 6.0).astype(np.float32)
        pre_vh = rng.normal(-14.0, 1.5, size=(sz, sz)).astype(np.float32)
        valid = np.ones((sz, sz), dtype=bool)

        for m in METHODS:
            det = build_detector(DetectorConfig(method=m, seed=42))
            tracemalloc.start()
            t0 = time.perf_counter()
            det.detect(vv, vh, valid, pre_vv_db=pre_vh + 6.0, pre_vh_db=pre_vh)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            rows.append(
                {
                    "scene_size": f"{sz}x{sz}",
                    "method": m,
                    "runtime_ms": round(dt_ms, 2),
                    "peak_mem_mb": round(peak_bytes / (1024 * 1024), 2),
                }
            )

    out_json = Path("docs/results/m8_benchmarks.json")
    out_md = Path("docs/results/m8_benchmarks.md")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# ECHO-SAR Runtime & Peak Memory Benchmarks",
        "",
        "| Scene Size | Method | Runtime (ms) | Peak Traced Mem (MB) |",
        "|---|---|---|---|",
        *[
            f"| {r['scene_size']} | `{r['method']}` | {r['runtime_ms']} | {r['peak_mem_mb']} |"
            for r in rows
        ],
        "",
    ]
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(rows)} benchmark rows to {out_md}")


if __name__ == "__main__":
    main()
