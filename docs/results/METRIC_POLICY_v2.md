# ECHO-SAR v2 Metric Policy (`docs/results/METRIC_POLICY_v2.md`)

**Effective**: Milestone M10 (v2)  
**Supersedes**: v1 chip-mean IoU reporting in `M5_RESULTS.md` and `M6_RESULTS.md` (archived in `docs/results/archive/`).

---

## Policy Specification

1. **Primary Metric — Pooled Event-Level IoU & F1**:
   - Confusion counts (`TP`, `FP`, `FN`, `TN`) are summed across all valid pixels (`label != -1`) of all chips belonging to an **event**, and `IoU`, `F1`, `Precision`, `Recall`, `Kappa`, and `Flooded-Area Error (%)` are computed on the pooled event totals.
   - Multi-event summaries aggregate **across events** (not unweighted across chips).
2. **Chip-Level Metrics Gate (Minimum Reference-Positive Area)**:
   - Chip-level `IoU` and `F1` are reported **only** for chips where the reference-positive fraction is at least `min_pos_fraction = 0.005` (`0.5%` of valid pixels, $\approx 0.131\text{ km}^2$ on a $512\times 512$ 10 m chip; configurable).
   - Near-empty chips (`pos_fraction < min_pos_fraction`) still contribute their `TP`, `FP`, `FN`, `TN` counts to **pooled event-level** metrics.
3. **Near-Empty Reference Reporting (`False-Alarm Area`)**:
   - For chips below `min_pos_fraction`, chip-level `IoU` and `F1` are masked as `N/A` (`NaN`), and **False-Alarm Area ($\text{km}^2$)** is reported instead:
     $$\text{False-Alarm Area (km}^2) = \text{FP}_{\text{px}} \times A_{\text{px}}$$
     where $A_{\text{px}} = 10^{-4}\text{ km}^2$ for 10 m Sentinel-1 pixels.
4. **Multi-Tolerance Boundary F1**:
   - Boundary F1 is computed at morphological tolerances of **$1, 2, 3,$ and $5\text{ px}$** (`boundary_f1_1px`, `boundary_f1_2px`, `boundary_f1_3px`, `boundary_f1_5px`).
