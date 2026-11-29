# ECHO-SAR README Data & Asset Gaps (`docs/README_GAPS.md`)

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
