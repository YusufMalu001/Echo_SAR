# Milestone M19 Report — Final Data-Driven README (`v2.0.1-readme`)

**Date**: 2026-11-29  
**Tag**: `v2.0.1-readme`

---

## What Changed

1. **Shared Figure Style & Optimization** ([scripts/fig_style.py](file:///home/yusuf/Desktop/Echo_SAR/scripts/fig_style.py), [scripts/make_figures_v2.py](file:///home/yusuf/Desktop/Echo_SAR/scripts/make_figures_v2.py)):
   - Enforced Okabe-Ito colorblind-safe palette, `>= 12 pt` fonts, white background, `dpi=200`, `<= 1600 px` width, `< 500 KB` per PNG, plus `.svg` vector exports and `workbench_walkthrough.gif` + `social_preview.png` (`1280x640`).
2. **Data-Driven README Build System** ([scripts/build_readme.py](file:///home/yusuf/Desktop/Echo_SAR/scripts/build_readme.py), [templates/README.md.j2](file:///home/yusuf/Desktop/Echo_SAR/templates/README.md.j2), [Makefile](file:///home/yusuf/Desktop/Echo_SAR/Makefile)):
   - `make readme` aggregates `docs/results/*.json`, `benchmarks/echo_bench/leaderboard.json`, `CITATION.cff`, `.github/workflows/ci.yml`, and `docs/CLAIMS.md` into `docs/results/readme_metrics.json` and renders `README.md` (`16,211 bytes` < `60 KB`), `docs/README_FIGURES.md`, and `docs/README_GAPS.md`.
3. **Quality Gates** ([tests/test_readme.py](file:///home/yusuf/Desktop/Echo_SAR/tests/test_readme.py)):
   - Enforces metric sync with `readme_metrics.json`, broken-link checks, descriptive alt text, PNG size/dimension limits, total `docs/figures/` `< 25 MB`, Mermaid syntax checks, and zero `UNSUPPORTED` claims.

## Gaps Logged (`docs/README_GAPS.md`)
- M12 (temporal HMM/BOCPD) and M13 (Tier B GPU foundation models) not yet executed; omitted from results and marked `PENDING` in ECHO-Bench.
- FwDET depths remain `UNVALIDATED`; `India_Bihar` has `WEAK` reference; `social_preview.png` requires manual GitHub Settings upload; no Zenodo DOI minted yet.
