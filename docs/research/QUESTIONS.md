# ECHO-SAR Research Questions (RQ1–RQ7)

Track 1: **Sentinel-1 SAR Flood Extent Mapping**.
Every RQ maps directly to controlled experiments in [experiments/PLAN.md](file:///home/yusuf/Desktop/Echo_SAR/experiments/PLAN.md).

---

## RQ1: Speckle Filtering vs. Downstream Accuracy & Boundary Preservation
- **Question**: How do classical spatial speckle filters (Lee, Refined Lee, Gamma-MAP, Non-Local Means) and multi-temporal filtering trade off noise suppression (ENL) against downstream flood-extent IoU and shoreline Boundary F-score?
- **Hypothesis**: Edge-preserving filters (Refined Lee, NLM) and multi-temporal Quegan-Yu filtering will achieve higher Boundary F-score ($\ge +0.03$) than isotropic Lee/box filtering at matched ENL, while aggressive spatial windows (7x7) will degrade Boundary F-score on narrow riverine channels.
- **Primary Metrics**: Flood IoU, Boundary F-score (2-pixel tolerance), Equivalent Number of Looks (ENL) on homogeneous water/land patches.
- **Secondary Metrics**: Precision, Recall, Omission/Commission error, CPU runtime per chip.
- **Expected Failure Mode**: Over-smoothing narrow braided river channels (e.g., Assam, India) or small floodwater pockets, inflating omission error on thin features.
- **Experiments**: `E1`, `E2`.

## RQ2: Fixed vs. Adaptive vs. Time-Series Change Detection
- **Question**: To what extent do adaptive split-based thresholding (HSBA/Kittler-Illingworth) and bi-temporal/multi-temporal log-ratio change detection outperform fixed global dB and Otsu thresholding across diverse flood regimes?
- **Hypothesis**: Adaptive HSBA will outperform global Otsu when floodwater fraction is $<10\%$ or $>90\%$, and bi-temporal log-ratio change detection will reduce commission error in radar-shadowed or permanently dark-soil regions by $\ge 20\%$ relative to single-date thresholding.
- **Primary Metrics**: Flood IoU, F1, Commission Error, Omission Error, Flooded-Area Error (%).
- **Secondary Metrics**: Cohen's $\kappa$, Boundary F-score.
- **Expected Failure Mode**: Bi-temporal change detection fails when the pre-flood reference scene already contains seasonal water or wet soil, or when orbit/incidence-angle mismatch introduces geometric/radiometric bias.
- **Experiments**: `E5`, `E6`, `E7`.

## RQ3: Effect of Preprocessing Path (HyP3 RTC vs. SNAP vs. From-Scratch)
- **Question**: How sensitive are downstream flood masks and optimal thresholds to the Sentinel-1 preprocessing pipeline (ASF HyP3 GAMMA $\gamma^0$ RTC vs. ESA SNAP $\gamma^0$/$\sigma^0$ vs. from-scratch calibration/terrain-correction)?
- **Hypothesis**: Terrain-flattened $\gamma^0$ RTC (HyP3 / SNAP Terrain Flattening) will reduce topographic false positives on steep slopes compared to ellipsoid-projected $\sigma^0$ (Sen1Floods11 default / from-scratch $\sigma^0$), while showing $<0.02$ IoU divergence in flat alluvial floodplains.
- **Primary Metrics**: Flood IoU, Commission Error on sloped terrain ($>5^\circ$), Inter-pipeline mask agreement ($\kappa$).
- **Secondary Metrics**: Threshold stability across events, runtime.
- **Expected Failure Mode**: Resampling kernel differences (bilinear vs. bicubic) and DEM alignment offsets (10 m vs. 30 m Copernicus DEM) causing systematic 1-pixel boundary shifts.
- **Experiments**: `E3`, `E4`.

## RQ4: Terrain (HAND) & Permanent-Water Masking Effect on False Positives
- **Question**: How much commission error is eliminated by applying Copernicus DEM Height Above Nearest Drainage (HAND) and JRC Global Surface Water (GSW) exclusion masks, and at what HAND threshold does true upland/pluvial flood omission become unacceptable?
- **Hypothesis**: Combining a `HAND <= 15 m` mask with JRC GSW permanent-water separation will reduce false-positive commission error by $\ge 25\%$ in hilly/urban basins without increasing omission error by more than $2\%$ in fluvial floodplains.
- **Primary Metrics**: Commission Error, Omission Error, Flood IoU, Flooded-Area Error (%).
- **Secondary Metrics**: Precision, Recall.
- **Expected Failure Mode**: Pluvial/flash floods in perched valleys or urban drainage basins above the HAND threshold (e.g., `HAND > 15 m`) get erroneously masked out, causing severe omission errors.
- **Experiments**: `E8`.

## RQ5: Cross-Event Generalization (Leave-One-Event-Out)
- **Question**: How severely do classical adaptive methods and learned models degrade when evaluated on unseen geographic events and climate regimes (Leave-One-Event-Out, LOEO)?
- **Hypothesis**: Learned models trained on a subset of Sen1Floods11 events will suffer a larger IoU drop ($\Delta \text{IoU} > 0.05$) under LOEO shift across climates (e.g., arid Pakistan vs. tropical India/Cambodia) than unsupervised adaptive HSBA + HAND, unless normalized/augmented properly.
- **Primary Metrics**: LOEO Mean IoU, Per-Event IoU, Scene-level Bootstrap 95% CI, Paired Wilcoxon $p$-value.
- **Secondary Metrics**: F1, Cohen's $\kappa$, Flooded-Area Error (%).
- **Expected Failure Mode**: Vegetation double-bounce (flooded forest/mangroves/rice paddies) and wind-roughened open water shifting VV/VH backscatter distributions outside training-event ranges.
- **Experiments**: `E9`, `E10`.

## RQ6: Uncertainty Calibration & Conformal Risk Control
- **Question**: Can split conformal prediction / Conformal Risk Control (CRC) on pixel-level flood scores provide valid empirical omission-risk guarantees under cross-event shift without collapsing into overly conservative (inflated) flood masks?
- **Hypothesis**: Source-calibrated CRC will achieve target omission risk $\alpha$ in-distribution but will either under-cover or inflate predicted flood area ($>20\%$ excess area) on shifted target events unless local/event-aware recalibration is applied.
- **Primary Metrics**: Empirical Omission Risk vs. Target $\alpha$, Excess Predicted Area (%), Flood IoU at calibrated threshold, Expected Calibration Error (ECE).
- **Secondary Metrics**: Coverage-informativeness curve.
- **Expected Failure Mode**: Under severe domain shift (e.g., high wind roughening water backscatter), CRC drives the threshold so high that dry land is flooded in the prediction set to satisfy the risk bound.
- **Experiments**: `E11`, `E12`.

## RQ7: Classical Pipelines vs. Small CPU-Trainable CNN
- **Question**: Does a small, reproducible U-Net (trained on CPU within the `<15 min` demo budget) outperform the best classical pipeline (Multi-temporal/Refined-Lee + HSBA + HAND/GSW) on held-out flood events, and where do each fail?
- **Hypothesis**: On in-distribution events, the small U-Net will outperform classical HSBA+HAND by $\ge +0.05$ IoU, especially in complex textures; on out-of-distribution events with scarce training analogs, classical HSBA+HAND+change-detection will remain competitive or more reliable.
- **Primary Metrics**: LOEO Flood IoU, F1, Boundary F-score, CPU Inference/Training Time.
- **Secondary Metrics**: Flooded-Area Error (%), Omission/Commission Error.
- **Expected Failure Mode**: Small U-Net overfits to Sen1Floods11 sensor/preprocessing artifacts and fails on raw CDSE/HyP3 scenes without radiometric harmonization.
- **Experiments**: `E13`, `E14`.
