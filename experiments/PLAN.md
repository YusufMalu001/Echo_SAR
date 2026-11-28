# ECHO-SAR Experiment Plan (E1–E14)

All experiments are driven by YAML configs via `echo-sar run --config configs/<exp>.yaml`, use fixed random seeds (`seed: 42`), and write outputs to `experiments/<id>/<timestamp>/` containing `config.yaml`, `git_sha.txt`, `manifest_hash.txt`, `metrics.json`, `figures/`, and `run.log`.

---

## Evaluation Metrics & Statistical Protocol

### Pixel & Object Metrics (computed per scene/chip and aggregated)
1. **Precision**, **Recall**, **F1-Score**, **Intersection over Union (IoU)**
2. **Cohen's Kappa ($\kappa$)** — chance-corrected agreement
3. **Omission Error** ($1 - \text{Recall}$) & **Commission Error** ($1 - \text{Precision}$)
4. **Boundary F-Score** (2-pixel morphological boundary tolerance, following Cheng et al. 2021)
5. **Flooded-Area Error (%)**: $\frac{\hat{A}_{\text{flood}} - A_{\text{flood}}}{A_{\text{flood}}} \times 100\%$

### Statistical Testing Protocol
- **Scene-level Bootstrap 95% CI**: $B = 2000$ resamples with replacement over scenes/chips (not pixels, avoiding spatial autocorrelation inflation).
- **Paired Comparison**: Two-sided **Wilcoxon signed-rank test** ($\alpha = 0.05$, Holm-Bonferroni corrected for multiple comparisons) on per-scene IoU and Boundary F-score.
- **Generalization**: **Leave-One-Event-Out (LOEO)** cross-validation across Sen1Floods11 events.

---

## Experiment Matrix (E1–E14)

| ID | RQ | Title & Design | Dataset | Primary Decision Rule |
|---|---|---|---|---|
| **E1** | RQ1 | **Single-Date Speckle Filter Ablation**: Compare None, Box 3x3, Lee (3x3, 5x5), Refined Lee (5x5), Gamma-MAP (5x5), and NLM on VH/VV before Otsu thresholding. | Sen1Floods11 hand-labeled demo subset | Adopt filter $f^*$ only if $\Delta \text{IoU} > 0$ and $\Delta \text{Boundary F} \ge +0.02$ ($p < 0.05$ Wilcoxon) over unfiltered baseline. |
| **E2** | RQ1 | **Filter Window & Multi-Temporal Quegan-Yu Ablation**: Sweep window sizes (3x3, 5x5, 7x7) and compare best single-date filter vs. Quegan-Yu multi-temporal filter (using pre-flood stack). | Sen1Floods11 + CDSE pre-flood S1 pairs | Prefer multi-temporal Quegan-Yu if $\Delta \text{Boundary F} \ge +0.03$ at equal/higher ENL and runtime $< 15$ min. |
| **E3** | RQ3 | **Preprocessing Path Comparison (Flat vs. Sloped)**: Compare Sen1Floods11 default $\sigma^0$ vs. ASF HyP3 $\gamma^0$ RTC vs. SNAP RTC vs. local $\sigma^0\to\gamma^0$ projection on matched scenes. | Demo events (India-Assam, Bolivia, Spain) | If flat-terrain $\Delta \text{IoU} < 0.02$ and sloped-terrain commission drops $\ge 15\%$ with $\gamma^0$ RTC, standardize on $\gamma^0$ RTC. |
| **E4** | RQ3 | **Resampling & DEM Resolution Sensitivity**: Compare bilinear vs. bicubic resampling and 30 m Copernicus DEM vs. 90 m DEM in RTC/terrain masking. | Demo events (Spain, India-Assam) | Select fastest resampling/DEM combo with $\Delta \text{IoU} < 0.01$ and $\Delta \text{Boundary F} < 0.01$. |
| **E5** | RQ2 | **Single-Date Thresholding Comparison**: Global Otsu vs. Kittler-Illingworth vs. Split-Based KI (Martinis) vs. Hierarchical Split-Based (HSBA, Chini). | Sen1Floods11 hand-labeled split | Adopt HSBA as classical single-date baseline if it beats Global Otsu by $\ge +0.03$ IoU on low-water-fraction ($<10\%$) chips. |
| **E6** | RQ2 | **Bi-Temporal Log-Ratio Change Detection**: Compare single-date HSBA vs. pre/post log-ratio + Generalized Gaussian KI thresholding (VV, VH, and VV+VH). | Demo events (CDSE pre + post S1 pairs) | Adopt bi-temporal log-ratio if commission error drops $\ge 20\%$ relative to single-date HSBA without $>0.02$ recall loss. |
| **E7** | RQ2 | **Multi-Temporal Z-Score / Baseline Stack**: Compare 1 pre-flood scene vs. $N \ge 3$ pre-flood scenes (median/std Z-score anomaly detection). | Demo events with $\ge 3$ pre-flood S1 scenes | Adopt multi-scene baseline if false positives from pre-flood wet soil drop $\ge 10\%$ vs. 1-pair log-ratio. |
| **E8** | RQ4 | **HAND & JRC GSW Exclusion Masking**: Sweep `HAND` thresholds ($5, 10, 15, 20, 30\text{ m}$) + JRC Global Surface Water permanent-water mask on top of E5/E6. | Sen1Floods11 + Copernicus DEM GLO-30 + JRC GSW | Choose `HAND` threshold maximizing IoU subject to Omission Error increase $\le 2\%$. |
| **E9** | RQ5 | **Classical Pipeline LOEO Generalization**: Evaluate tuned `HSBA + HAND + GSW` across all Sen1Floods11 events without per-event tuning. | Sen1Floods11 (all hand-labeled events) | Establish zero-tuning classical LOEO floor (mean IoU + 95% bootstrap CI + worst-event failure report). |
| **E10** | RQ5 | **Cross-Climate & Cross-Sensor Failure Audit**: Stratified evaluation by climate (tropical, arid, temperate) and landcover (urban, vegetated, open). | Sen1Floods11 + Demo events + S2 optical ref | Document top-3 failure modes per climate with diagnostic visual figures. |
| **E11** | RQ6 | **In-Distribution Conformal Risk Control (CRC)**: Calibrate pixel-level flood scores on validation split for target omission risk $\alpha \in \{0.05, 0.10, 0.15\}$. | Sen1Floods11 train/val/test | Verify empirical omission risk $\le \alpha$ on test split and log excess predicted area (%). |
| **E12** | RQ6 | **Cross-Event Conformal Shift Stress Test**: Evaluate source-calibrated CRC on held-out LOEO events vs. small target-set recalibration. | Sen1Floods11 LOEO splits | Reject source-only CRC if excess predicted area exceeds $+25\%$ or IoU drops $>0.05$; test local recalibration. |
| **E13** | RQ7 | **Small CPU-Trainable U-Net Baseline**: Train lightweight U-Net (e.g., 16-base channels, VV+VH+HAND) on Sen1Floods11 train split on CPU ($<15$ min demo budget). | Sen1Floods11 train/val/test | Proceed to LOEO comparison only if CPU training finishes $<15$ min and beats E5 Otsu by $\ge +0.05$ IoU. |
| **E14** | RQ7 | **Head-to-Head Classical vs. Small-CNN (LOEO)**: Paired comparison of best classical pipeline (`E6/E8`) vs. Small U-Net (`E13`) across LOEO events. | Sen1Floods11 LOEO + Demo events | Recommend classical if U-Net LOEO $\Delta \text{IoU} < +0.02$ or fails Wilcoxon ($p \ge 0.05$); otherwise recommend hybrid/CNN with failure caveats. |
