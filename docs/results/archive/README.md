# Archived v1 Results (`docs/results/archive/`)

These files are the original `v1.0.1-audited` results superseded in **Milestone M10** under **v2 Addendum Rule 1** and **Part B Metric Policy** (`docs/results/METRIC_POLICY_v2.md`).

**Reason for Supersession**:
1. `v1` `M5_RESULTS.md` and `M6_RESULTS.md` averaged chip-level IoU across $N=5$ demo chips, including near-empty `Pakistan_43105` (`0.1036%` flood pixels), which collapsed chip IoU (`0.0005`) and inflated area error (`+19,826%`).
2. `v1` used proxy/synthetic terrain masks rather than cached Copernicus DEM GLO-30 + JRC permanent water.
3. `v2` reports pooled event-level IoU/F1 as primary, gates chip-level IoU at `>= 0.5%` positive area (reporting false-alarm $\text{km}^2$ for near-empty chips), includes multi-tolerance Boundary F1 (`1, 2, 3, 5 px`), and scales to the full Sen1Floods11 hand-labeled split + external OOD datasets.
