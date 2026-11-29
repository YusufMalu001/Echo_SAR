"""Data-driven README builder: aggregates docs/results/* + CLAIMS.md -> readme_metrics.json -> README.md."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader


def _parse_claims_md(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|") or line.startswith("| Claim") or line.startswith("|---"):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) >= 5:
            rows.append(
                {
                    "claim": parts[0],
                    "evidence": parts[1].strip("`"),
                    "commit": parts[2].strip("`"),
                    "status": parts[3].strip("`"),
                    "reason": parts[4],
                }
            )
    return rows


def _parse_citation_cff(path: Path) -> dict[str, str]:
    txt = path.read_text(encoding="utf-8")
    out: dict[str, str] = {}
    for key in ("version", "date-released", "title", "repository-code", "license"):
        m = re.search(rf"^{key}:\s*\"?([^\n\"]+)\"?", txt, flags=re.MULTILINE)
        if m:
            out[key] = m.group(1).strip()
    return out


def aggregate_metrics() -> dict[str, Any]:
    res = Path("docs/results")
    m10 = json.loads((res / "v2_m10_summary.json").read_text())
    m11 = json.loads((res / "m11_summary.json").read_text())
    m14 = json.loads((res / "m14_summary.json").read_text())
    m15 = json.loads((res / "m15_summary.json").read_text())
    m16 = json.loads((res / "m16_summary.json").read_text())
    m17 = json.loads((res / "m17_summary.json").read_text())
    m13_lite = json.loads((res / "m13_lite_summary.json").read_text())
    m8 = json.loads((res / "m8_benchmarks.json").read_text())
    lb = json.loads(Path("benchmarks/echo_bench/leaderboard.json").read_text())
    claims = _parse_claims_md(Path("docs/CLAIMS.md"))
    citation = _parse_citation_cff(Path("CITATION.cff"))
    ci_txt = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    ci_m = re.search(r"^name:\s*(.+)$", ci_txt, flags=re.MULTILINE)
    ci_name = ci_m.group(1).strip() if ci_m else "CI"

    s11_m = json.loads(Path("manifests/v2/sen1floods11_hand_all.json").read_text())
    s11_w = json.loads(Path("manifests/v2/sen1floods11_weak_train.json").read_text())
    ks_m = json.loads(Path("manifests/v2/kuro_siwo_ood.json").read_text())
    usf_m = json.loads(Path("manifests/v2/urbansarfloods_ood.json").read_text())

    # Figure metadata (all PNGs + GIF in docs/figures/)
    fig_dir = Path("docs/figures")
    fig_sizes = {
        p.name: round(p.stat().st_size / 1024.0, 1)
        for p in sorted(fig_dir.iterdir())
        if p.suffix in (".png", ".gif", ".svg")
    }

    # Index static_db & adaptive methods from m10
    ev_by_tag = {r["method_tag"]: r for r in m10["event_summary"]}
    m8_512 = [r for r in m8 if r["scene_size"] == "512x512"]

    metrics: dict[str, Any] = {
        "version": citation.get("version", "2.0.0"),
        "date_released": citation.get("date-released", "2026-11-29"),
        "license": citation.get("license", "MIT"),
        "ci_workflow": ci_name,
        "repo_url": citation.get("repository-code", "https://github.com/YusufMalu001/Echo_SAR"),
        "datasets": {
            "sen1floods11_hand_chips": s11_m["n_chips"],
            "sen1floods11_hand_events": len(s11_m["events"]),
            "sen1floods11_weak_chips": s11_w["n_chips"],
            "kuro_siwo_chips": ks_m["n_chips"],
            "urbansarfloods_chips": usf_m["n_chips"],
        },
        "m10": {
            "n_near_empty": m10["n_near_empty_chips"],
            "near_empty_pct": round(100.0 * m10["n_near_empty_chips"] / m10["n_sen1floods11_chips"], 1),
            "ceiling_1px": round(m10["label_noise_ceiling"]["mean_jitter_1px_iou"], 4),
            "ceiling_2px": round(m10["label_noise_ceiling"]["mean_jitter_2px_iou"], 4),
            "event_summary": m10["event_summary"],
            "by_tag": ev_by_tag,
            "ood": m10["ood_summary"],
            "lmm_icc": m10["lmm_comparisons"][0]["icc_event"],
            "lmm": m10["lmm_comparisons"],
            "wilcoxon_power": m10["wilcoxon_bayesian_power"],
            "sbb": m10["spatial_block_bootstrap"],
        },
        "m11": {
            "e15": m11["e15_missed_area"],
            "e16": m11["e16_ablation"],
            "e17": m11["e17_coherence_value"],
            "e18": m11["e18_stratification"],
            "bright_cfar_urban": m11["bright_flood_cfar_urban"],
        },
        "m14": {
            "e28_agg": m14["e28_sen1floods11_agg"],
            "e28_ood": [r for r in m14["e28_per_event_and_ood"] if r["dataset"] != "sen1floods11"],
            "e29": m14["e29_crc_recall"],
            "e30": m14["e30_aurc_mean"],
            "e31": m14["e31_active_learning"],
        },
        "m15": {
            "e32_fp_red": m15["e32_connectivity_filter"]["mean_fp_reduction_pct"],
            "e32_rec_loss": m15["e32_connectivity_filter"]["mean_recall_loss_pct"],
            "e33": m15["e33_depth_sensitivity"],
            "assam": m15["e34_india_assam_impact"],
            "bihar": m15["e34_india_bihar_impact"],
        },
        "m16": {
            "replay": m16["e35_e37_replay"],
            "pareto": m16["e36_accuracy_latency"],
        },
        "m17": {
            "ranking": m17["e38_robustness_ranking"],
            "sanity": m17["e39_explainability"]["gradcam_sanity"],
            "del_ins": m17["e39_explainability"]["deletion_insertion"],
            "shap_top": m17["e39_explainability"]["top_tree_shap"][:5],
            "taxonomy": m17["e40_failure_taxonomy_top200"],
        },
        "m13_lite": m13_lite,
        "m8_512": m8_512,
        "leaderboard": lb,
        "claims": claims,
        "weak_claims": [c for c in claims if c["status"] == "WEAK"],
        "supported_claims": [c for c in claims if c["status"] == "SUPPORTED"],
        "figure_sizes_kb": fig_sizes,
    }
    (res / "readme_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    metrics = aggregate_metrics()
    env = Environment(loader=FileSystemLoader("templates"), keep_trailing_newline=True)
    tmpl = env.get_template("README.md.j2")
    rendered = tmpl.render(**metrics)
    Path("README.md").write_text(rendered, encoding="utf-8")

    # Write docs/README_FIGURES.md
    fig_lines = [
        "# ECHO-SAR v2.0.0 Figure Index (`docs/README_FIGURES.md`)",
        "",
        "Generated automatically by `scripts/build_readme.py`.",
        "",
        "| Figure | Size (KB) | Generating Command | Source Data |",
        "|---|---|---|---|",
    ]
    for name, kb in sorted(metrics["figure_sizes_kb"].items()):
        fig_lines.append(f"| `{name}` | {kb} | `make figures` | `docs/results/*.json` & `data/raw/` |")
    Path("docs/README_FIGURES.md").write_text("\n".join(fig_lines) + "\n", encoding="utf-8")

    # Write docs/README_GAPS.md
    gaps_txt = """# ECHO-SAR README Data & Asset Gaps (`docs/README_GAPS.md`)

Per M19 Rule 3, missing milestones or external assets are logged here rather than invented:

1. **M12 (Temporal HMM / BOCPD / Sub-pixel Unmixing) & M13 (Tier B 16 GB GPU Foundation Models)**:
   - Not yet executed in this Tier A CPU release; omitted from the README results sections and marked `PENDING` in `benchmarks/echo_bench/LEADERBOARD.md`.
2. **FwDET Floodwater Depth (`M15`)**:
   - Marked `UNVALIDATED` due to lack of public in-situ gauge depth ground truth for `India_Assam` and `India_Bihar`.
3. **Bihar Agency Vector & Live Overpass Roads (`M15`)**:
   - `India_Bihar` has no public agency flood vector (`WEAK` reference); public Overpass API timed out (`UNVERIFIED` in `docs/SOURCES.md`).
4. **GitHub Social Preview Upload (`docs/figures/social_preview.png`)**:
   - Generated at `1280x640` (`134 KB`). Upload manually under GitHub Repository `Settings -> General -> Social preview`.
5. **Zenodo DOI Badge**:
   - `.zenodo.json` is committed, but no Zenodo archive DOI has been minted yet, so no DOI badge is displayed in `README.md`.
"""
    Path("docs/README_GAPS.md").write_text(gaps_txt, encoding="utf-8")
    print(f"Built README.md ({Path('README.md').stat().st_size} bytes), docs/README_FIGURES.md, and docs/README_GAPS.md")


if __name__ == "__main__":
    main()
