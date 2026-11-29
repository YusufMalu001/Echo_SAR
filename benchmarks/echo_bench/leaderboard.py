"""ECHO-Bench v2.0.0 splits & leaderboard generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_echo_bench_artifacts(
    out_dir: Path = Path("benchmarks/echo_bench"),
    results_dir: Path = Path("docs/results"),
) -> dict[str, Any]:
    """Generate fixed splits.json and LEADERBOARD.md/json from verified M10/M11/M17 outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    s11 = json.loads(Path("manifests/v2/sen1floods11_hand_all.json").read_text())
    ks = json.loads(Path("manifests/v2/kuro_siwo_ood.json").read_text())
    usf = json.loads(Path("manifests/v2/urbansarfloods_ood.json").read_text())

    splits = {
        "benchmark_version": "2.0.0",
        "metric_policy": "docs/results/METRIC_POLICY_v2.md",
        "in_distribution_loeo": {
            "dataset": "sen1floods11_hand",
            "n_chips": s11["n_chips"],
            "events": s11["events"],
        },
        "external_ood": {
            "kuro_siwo": {"n_chips": ks["n_chips"], "license": ks["license"]},
            "urbansarfloods": {"n_chips": usf["n_chips"], "license": usf["license"]},
        },
    }
    (out_dir / "splits.json").write_text(json.dumps(splits, indent=2))

    m10 = json.loads((results_dir / "v2_m10_summary.json").read_text())
    m11 = json.loads((results_dir / "m11_summary.json").read_text())
    m17 = json.loads((results_dir / "m17_summary.json").read_text())

    entries: list[dict[str, Any]] = []
    for row in m10["event_summary"]:
        entries.append(
            {
                "submission": row["method_tag"],
                "family": "Classical",
                "sen1floods11_event_iou": row["event_iou_mean"],
                "sen1floods11_event_f1": row["event_f1_mean"],
                "boundary_f1_2px": row["boundary_f1_2px"],
                "echo_c_mean_iou": m17["e38_robustness_ranking"].get(row["method_tag"].split("+")[0], "N/A"),
                "status": "EVALUATED",
            }
        )

    entries.append(
        {
            "submission": "GBDT (13 physics features, M11)",
            "family": "Tree (GBDT)",
            "sen1floods11_event_iou": "OOD/Multi-class (UsF Open=0.3793)",
            "sen1floods11_event_f1": "UsF Open=0.5500",
            "boundary_f1_2px": "N/A",
            "echo_c_mean_iou": m17["e38_robustness_ranking"]["gbdt"],
            "status": "EVALUATED",
        }
    )
    entries.append(
        {
            "submission": "MultiClassFloodUNet (13 ch, Tier A CPU, M11)",
            "family": "CNN",
            "sen1floods11_event_iou": "OOD/Multi-class (UsF=0.0000)",
            "sen1floods11_event_f1": "0.0000",
            "boundary_f1_2px": "N/A",
            "echo_c_mean_iou": m17["e38_robustness_ranking"]["unet"],
            "status": "EVALUATED (Tier A)",
        }
    )
    entries.append(
        {
            "submission": "Temporal HMM / BOCPD (M12)",
            "family": "Temporal",
            "sen1floods11_event_iou": "PENDING",
            "sen1floods11_event_f1": "PENDING",
            "boundary_f1_2px": "PENDING",
            "echo_c_mean_iou": "PENDING",
            "status": "PENDING",
        }
    )
    m13_path = results_dir / "m13_lite_summary.json"
    if m13_path.exists():
        m13 = json.loads(m13_path.read_text())
        for fk, lbl_name in (("100pct", "100%"), ("25pct", "25%"), ("5pct", "5%")):
            u = m13["tuned_unet"][fk]
            entries.append(
                {
                    "submission": f"TunedFloodUNet ({lbl_name}, 3 seeds, M13-lite)",
                    "family": "CNN (3-event held-out)",
                    "sen1floods11_event_iou": f"{u['mean_held_out_iou']} (Bolivia/India/Spain)",
                    "sen1floods11_event_f1": f"ECE={u['mean_ece_after']}",
                    "boundary_f1_2px": "N/A",
                    "echo_c_mean_iou": "N/A",
                    "status": f"EVALUATED ({m13['comparison']['winner']})",
                }
            )
    entries.append(
        {
            "submission": "TerraMind-1.0-small/base (M13)",
            "family": "Foundation Model",
            "sen1floods11_event_iou": "SKIPPED (CPU-only host)",
            "sen1floods11_event_f1": "N/A",
            "boundary_f1_2px": "N/A",
            "echo_c_mean_iou": "N/A",
            "status": "SKIPPED (Tier B GPU required)",
        }
    )

    lines = [
        "# ECHO-Bench v2.0.0 Leaderboard",
        "",
        "| Submission | Family | Sen1Floods11 Event IoU | Event F1 | Boundary F1 (2 px) | ECHO-C Mean IoU | Status |",
        "|---|---|---|---|---|---|---|",
    ]
    for e in entries:
        lines.append(
            f"| `{e['submission']}` | {e['family']} | {e['sen1floods11_event_iou']} | {e['sen1floods11_event_f1']} | {e['boundary_f1_2px']} | {e['echo_c_mean_iou']} | {e['status']} |"
        )
    (out_dir / "LEADERBOARD.md").write_text("\n".join(lines) + "\n")
    (out_dir / "leaderboard.json").write_text(json.dumps(entries, indent=2))
    return {"n_entries": len(entries), "splits_chips": s11["n_chips"]}


if __name__ == "__main__":
    print(json.dumps(build_echo_bench_artifacts(), indent=2))
