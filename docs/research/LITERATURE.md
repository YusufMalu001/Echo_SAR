# ECHO-SAR Literature Map

All references below were verified via live search/DOI lookup on `2026-11-28`. Any specific numeric metric not directly observed in the opened abstract/summary is explicitly marked `UNVERIFIED` rather than extrapolated.

---

## 1. SAR Flood Mapping (Thresholding, Hierarchical, & Change Detection)

### [L01] Otsu (1979) — Global Histogram Thresholding
- **Citation**: N. Otsu, "A Threshold Selection Method from Gray-Level Histograms," *IEEE Trans. Syst., Man, Cybern.*, vol. SMC-9, no. 1, pp. 62–66, 1979. DOI: [10.1109/TSMC.1979.4310076](https://doi.org/10.1109/TSMC.1979.4310076)
- **Claim**: Maximizing between-class variance yields an optimal unsupervised threshold for bimodal gray-level histograms.
- **Method**: Non-parametric 1D histogram variance maximization.
- **Dataset**: Methodological (general gray-level images).
- **Reported Metric**: N/A (foundational algorithm).
- **Constraint on ECHO-SAR**: Serves as our baseline single-scene thresholding method (E1, E5); fails when floodwater occupies <5% or >95% of a scene (unimodal histogram), motivating split-based/hierarchical thresholding.

### [L02] Kittler & Illingworth (1986) — Minimum Error Thresholding
- **Citation**: J. Kittler and J. Illingworth, "Minimum error thresholding," *Pattern Recognition*, vol. 19, no. 1, pp. 41–47, 1986. DOI: [10.1016/0031-3203(86)90030-0](https://doi.org/10.1016/0031-3203(86)90030-0)
- **Claim**: Fitting a mixture of two Gaussians and minimizing classification error outperforms Otsu when class variances or priors are unequal.
- **Method**: Iterative minimum-error parametric thresholding.
- **Dataset**: Methodological.
- **Reported Metric**: N/A (foundational algorithm).
- **Constraint on ECHO-SAR**: Core thresholding engine for split-based SAR flood mapping (E5, E6); requires handling unequal land/water variance in dB backscatter.

### [L03] Martinis et al. (2009) — Split-Based Automatic Thresholding
- **Citation**: S. Martinis, A. Twele, and S. Voigt, "Towards operational near real-time flood detection using a split-based automatic thresholding procedure on high resolution TerraSAR-X data," *Nat. Hazards Earth Syst. Sci.*, vol. 9, no. 2, pp. 303–314, 2009. DOI: [10.5194/nhess-9-303-2009](https://doi.org/10.5194/nhess-9-303-2009)
- **Claim**: Splitting a scene into sub-tiles and selecting bimodal tiles for Kittler-Illingworth thresholding enables unsupervised NRT flood mapping even when global water fraction is small.
- **Method**: Quad-tile splitting + bimodality test + Kittler-Illingworth thresholding.
- **Dataset**: TerraSAR-X flood scenes (`UNVERIFIED` exact scene count/scores).
- **Reported Metric**: `UNVERIFIED` (full text not opened).
- **Constraint on ECHO-SAR**: Direct blueprint for our split-based adaptive thresholding baseline in RQ2/E5.

### [L04] Twele et al. (2016) — Automated Sentinel-1 Flood Chain
- **Citation**: A. Twele, W. Cao, S. Plank, and S. Martinis, "Sentinel-1-based flood mapping: a fully automated processing chain," *Int. J. Remote Sens.*, vol. 37, no. 13, pp. 2990–3004, 2016. DOI: [10.1080/01431161.2016.1192304](https://doi.org/10.1080/01431161.2016.1192304)
- **Claim**: Combining Sentinel-1 IW GRD preprocessing, split-based thresholding, fuzzy-logic post-processing, and auxiliary DEM/slope exclusion yields operational flood masks.
- **Method**: Split-based thresholding + fuzzy refinement + terrain slope masking.
- **Dataset**: Sentinel-1 IW GRD (`UNVERIFIED` exact scenes/metrics).
- **Reported Metric**: `UNVERIFIED`.
- **Constraint on ECHO-SAR**: Motivates RQ4 (terrain/slope/HAND exclusion) and fuzzy boundary post-processing.

### [L05] Chini et al. (2017) — Hierarchical Split-Based Approach (HSBA)
- **Citation**: M. Chini, R. Hostache, L. Giustarini, and P. Matgen, "A Hierarchical Split-Based Approach for Parametric Thresholding of SAR Images: Flood Inundation as a Test Case," *IEEE Trans. Geosci. Remote Sens.*, vol. 55, no. 12, pp. 6975–6988, Dec. 2017. DOI: [10.1109/TGRS.2017.2737664](https://doi.org/10.1109/TGRS.2017.2737664)
- **Claim**: Hierarchical multi-scale tiling (HSBA) locates bimodal water/land distributions across variable flood extents without manual tile-size tuning.
- **Method**: Hierarchical quadtree split + Ashman's D / bimodality selection + parametric Gaussian mixture thresholding + region growing.
- **Dataset**: SAR flood scenes (`UNVERIFIED` exact metrics).
- **Reported Metric**: `UNVERIFIED`.
- **Constraint on ECHO-SAR**: Primary adaptive classical baseline for RQ2 (E5); region-growing step constrains how we handle flooded vegetation/boundary continuity.

### [L06] Bazi et al. (2005) — Unsupervised Log-Ratio Change Detection
- **Citation**: Y. Bazi, L. Bruzzone, and F. Melgani, "An unsupervised approach based on the generalized Gaussian model to automatic change detection in multitemporal SAR images," *IEEE Trans. Geosci. Remote Sens.*, vol. 43, no. 4, pp. 874–887, Apr. 2005. DOI: [10.1109/TGRS.2005.844387](https://doi.org/10.1109/TGRS.2005.844387)
- **Claim**: Log-ratio transforms multiplicative speckle into additive noise, and generalized Gaussian Kittler-Illingworth thresholding captures heavy-tailed change distributions.
- **Method**: Log-ratio operator + generalized Gaussian KI thresholding.
- **Dataset**: Multitemporal SAR scenes (`UNVERIFIED` exact scores).
- **Reported Metric**: `UNVERIFIED`.
- **Constraint on ECHO-SAR**: Foundational bi-temporal change detection method for RQ2 (E6).

### [L07] Giustarini et al. (2013) — Urban SAR Flood Change Detection
- **Citation**: L. Giustarini, R. Hostache, P. Matgen, G. J.-P. Schumann, P. D. Bates, and D. C. Mason, "A Change Detection Approach to Flood Mapping in Urban Areas Using TerraSAR-X," *IEEE Trans. Geosci. Remote Sens.*, vol. 51, no. 4, pp. 2417–2430, 2013. DOI: [10.1109/TGRS.2012.2210901](https://doi.org/10.1109/TGRS.2012.2210901)
- **Claim**: Multi-temporal change detection separates permanent shadows/roads from transient floodwater in complex urban/built-up areas.
- **Method**: Bi-temporal SAR change detection + backscatter modeling.
- **Dataset**: TerraSAR-X urban flood (`UNVERIFIED` exact scores).
- **Reported Metric**: `UNVERIFIED`.
- **Constraint on ECHO-SAR**: Explains why single-date thresholding fails in urban/shadowed scenes and motivates bi-temporal change detection (E6) and failure-case reporting.

### [L08] Wagner et al. (2020) & Wagner et al. (2025) — Copernicus GFM Architecture
- **Citation**: W. Wagner et al., "Data processing architectures for monitoring floods using Sentinel-1," *ISPRS Ann. Photogramm. Remote Sens. Spatial Inf. Sci.*, V-3-2020, pp. 641–648, 2020. DOI: [10.5194/isprs-annals-V-3-2020-641-2020](https://doi.org/10.5194/isprs-annals-V-3-2020-641-2020); and W. Wagner et al., "The fully-automatic Sentinel-1 Global Flood Monitoring service: Scientific challenges and future directions," *Remote Sens. Environ.*, 2025. DOI: [10.1016/j.rse.2025.115108](https://doi.org/10.1016/j.rse.2025.115108)
- **Claim**: Operational global flood monitoring benefits from an ensemble of independent SAR flood algorithms (TUW/LIST/DLR) plus exclusion masks and likelihood layers.
- **Method**: Multi-algorithm ensemble + Sentinel-1 backscatter datacube.
- **Dataset**: Global Sentinel-1 archive (`UNVERIFIED` exact numeric scores).
- **Reported Metric**: `UNVERIFIED`.
- **Constraint on ECHO-SAR**: Validates our modular separation of preprocessing, detection, exclusion masking, and uncertainty/likelihood outputs.

### [L09] Krullikowski et al. (2023) — Ensemble Likelihoods for GFM
- **Citation**: C. Krullikowski et al., "Estimating ensemble likelihoods for the Sentinel-1 based Global Flood Monitoring product of the Copernicus Emergency Management Service," *arXiv:2304.12488*, 2023. URL: [https://arxiv.org/abs/2304.12488](https://arxiv.org/abs/2304.12488)
- **Claim**: Combining algorithm agreement and pixel-level likelihoods communicates flood uncertainty more reliably than binary masks alone.
- **Method**: Ensemble likelihood estimation across 3 GFM algorithms.
- **Dataset**: Sentinel-1 GFM benchmark (`UNVERIFIED` exact scores).
- **Reported Metric**: `UNVERIFIED`.
- **Constraint on ECHO-SAR**: Informs `ChangeResult` schema design (continuous flood probability/likelihood + binary mask).

---

## 2. Speckle Filtering

### [L10] Lee (1980) — Local Statistics Speckle Filter
- **Citation**: J.-S. Lee, "Digital Image Enhancement and Noise Filtering by Use of Local Statistics," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. PAMI-2, no. 2, pp. 165–168, Mar. 1980. DOI: [10.1109/TPAMI.1980.4766994](https://doi.org/10.1109/TPAMI.1980.4766994)
- **Claim**: Minimum Mean Square Error (MMSE) filtering using local mean and variance suppresses multiplicative speckle while adapting to local contrast.
- **Method**: 2D sliding-window MMSE linear estimator.
- **Dataset**: Methodological.
- **Reported Metric**: N/A (foundational filter).
- **Constraint on ECHO-SAR**: Baseline speckle filter in E1/E2; known to blur sharp water-land boundaries at larger window sizes (5x5, 7x7).

### [L11] Lee (1981) — Refined Lee Filter
- **Citation**: J.-S. Lee, "Refined filtering of image noise using local statistics," *IEEE Trans. Syst., Man, Cybern.*, vol. 11, no. 2, pp. 138–147, 1981. DOI: [10.1109/TSMC.1981.4308638](https://doi.org/10.1109/TSMC.1981.4308638)
- **Claim**: Using edge-directed sub-windows around detected gradients preserves linear boundaries while smoothing homogeneous regions.
- **Method**: Directional 8-orientation gradient sub-window MMSE filter.
- **Dataset**: Methodological.
- **Reported Metric**: N/A.
- **Constraint on ECHO-SAR**: Key candidate in RQ1 (E1, E2) to test whether edge-directed filtering improves Boundary F-score over standard Lee.

### [L12] Frost et al. (1982) — Exponentially Damped Adaptive Filter
- **Citation**: V. S. Frost, J. A. Stiles, K. S. Shanmugan, and J. C. Holtzman, "A model for radar images and its application to adaptive digital filtering of multiplicative noise," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. PAMI-4, no. 2, pp. 157–166, Mar. 1982. DOI: [10.1109/TPAMI.1982.4767223](https://doi.org/10.1109/TPAMI.1982.4767223)
- **Claim**: Exponentially weighting neighbors by distance and local coefficient of variation balances speckle smoothing and edge preservation.
- **Method**: Minimum-MSE convolution kernel modulated by local variance-to-mean-squared ratio.
- **Dataset**: Methodological.
- **Reported Metric**: N/A.
- **Constraint on ECHO-SAR**: Included in speckle filter ablation (E1/E2) if needed; provides theoretical link between ENL and damping factor.

### [L13] Kuan et al. (1985) — Signal-Dependent Noise Filter
- **Citation**: D. T. Kuan, A. A. Sawchuk, T. C. Strand, and P. Chavel, "Adaptive Noise Smoothing Filter for Images with Signal-Dependent Noise," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. PAMI-7, no. 2, pp. 165–177, 1985. DOI: [10.1109/TPAMI.1985.4767641](https://doi.org/10.1109/TPAMI.1985.4767641)
- **Claim**: Exact linear MMSE estimator for multiplicative noise without Lee's Taylor-series approximation improves radiometric accuracy.
- **Method**: Exact multiplicative-to-additive LMMSE filter.
- **Dataset**: Methodological.
- **Reported Metric**: N/A.
- **Constraint on ECHO-SAR**: Establishes exact vs approximate LMMSE formulation for `echo_sar_core` speckle module.

### [L14] Lopes et al. (1990) & Baraldi & Parmiggiani (1995) — Gamma-MAP Filter
- **Citation**: A. Lopes, R. Touzi, and E. Nezry, "Adaptive speckle filtering and radar image quality," *Int. J. Remote Sens.*, vol. 11, no. 9, pp. 1715–1725, 1990. DOI: [10.1080/01431169008955122](https://doi.org/10.1080/01431169008955122); and A. Baraldi and F. Parmiggiani, "A refined gamma MAP SAR speckle filter with improved geometrical adaptivity," *IEEE Trans. Geosci. Remote Sens.*, vol. 33, no. 6, pp. 1245–1257, 1995. DOI: [10.1109/36.481907](https://doi.org/10.1109/36.481907)
- **Claim**: Modeling both radar reflectivity and speckle as Gamma-distributed yields a Maximum A Posteriori estimator that preserves point targets and texture.
- **Method**: Three-regime (homogeneous, heterogeneous, point-target) Gamma-MAP filter.
- **Dataset**: Methodological / SAR scenes.
- **Reported Metric**: N/A.
- **Constraint on ECHO-SAR**: Primary Bayesian speckle filter in RQ1 (E1, E2); requires known Equivalent Number of Looks (ENL) for Sentinel-1 IW GRD (~4.4 looks).

### [L15] Buades et al. (2005) & Deledalle et al. (2014) — Non-Local Means (NLM) for SAR
- **Citation**: A. Buades, B. Coll, and J.-M. Morel, "A non-local algorithm for image denoising," *CVPR*, 2005. DOI: [10.1109/CVPR.2005.38](https://doi.org/10.1109/CVPR.2005.38); and C.-A. Deledalle, L. Denis, F. Tupin, A. Reigber, and M. Jäger, "NL-SAR: A Unified Nonlocal Framework for Resolution-Preserving (Pol)(In)SAR Denoising," *IEEE Trans. Geosci. Remote Sens.*, 2015 (and *IEEE JSTARS* 2014). DOI: [10.1109/JSTARS.2014.2347171](https://doi.org/10.1109/JSTARS.2014.2347171)
- **Claim**: Patch-similarity weighting across a search window suppresses speckle while preserving thin linear features (rivers, levees).
- **Method**: Non-local patch-based weighted averaging adapted to SAR statistics.
- **Dataset**: SAR imagery (`UNVERIFIED` exact scores).
- **Reported Metric**: `UNVERIFIED`.
- **Constraint on ECHO-SAR**: Tested in RQ1 (E1, E2) specifically for boundary preservation (Boundary F-score) vs compute cost (<15 min laptop CPU budget).

### [L16] Quegan & Yu (2001) — Multi-Temporal SAR Filtering
- **Citation**: S. Quegan and J. J. Yu, "Filtering of multichannel SAR images," *IEEE Trans. Geosci. Remote Sens.*, vol. 39, no. 11, pp. 2373–2379, Nov. 2001. DOI: [10.1109/36.964973](https://doi.org/10.1109/36.964973)
- **Claim**: Combining spatial local means across $M$ co-registered temporal acquisitions reduces speckle variance by $\sim M$ without spatial resolution loss.
- **Method**: Optimal linear multi-channel/multi-temporal speckle filter.
- **Dataset**: Multitemporal SAR (`UNVERIFIED` exact scores).
- **Reported Metric**: `UNVERIFIED`.
- **Constraint on ECHO-SAR**: Directly tested in RQ1/RQ2 (E2, E7) when a pre-flood baseline stack is available.

### [L17] Rana & Suryanarayana (2019) — Speckle Filter Evaluation for Flood Mapping
- **Citation**: V. K. Rana and T. M. V. Suryanarayana, "Evaluation of SAR speckle filter technique for inundation mapping," *Remote Sens. Appl.: Soc. Environ.*, vol. 16, 100271, 2019. DOI: [10.1016/j.rsase.2019.100271](https://doi.org/10.1016/j.rsase.2019.100271)
- **Claim**: Choice of speckle filter measurably shifts flood extent area and classification accuracy in Sentinel-1 inundation mapping.
- **Method**: Comparative evaluation of adaptive SAR speckle filters.
- **Dataset**: Sentinel-1 flood scene (`UNVERIFIED` exact scores).
- **Reported Metric**: `UNVERIFIED`.
- **Constraint on ECHO-SAR**: Motivates RQ1's joint evaluation of ENL/edge preservation AND downstream flood IoU/Boundary F-score.

---

## 3. HAND & Terrain Exclusion

### [L18] Rennó et al. (2008) — HAND Terrain Descriptor
- **Citation**: C. D. Rennó et al., "HAND, a new terrain descriptor using SRTM-DEM: Mapping terra-firme rainforest environments in Amazonia," *Remote Sens. Environ.*, vol. 112, no. 9, pp. 3469–3481, 2008. DOI: [10.1016/j.rse.2008.03.018](https://doi.org/10.1016/j.rse.2008.03.018)
- **Claim**: Normalizing elevation relative to the nearest hydrologically connected drainage channel (Height Above Nearest Drainage) isolates terrain prone to saturation/inundation.
- **Method**: DEM flow-direction + drainage network extraction + vertical height difference.
- **Dataset**: SRTM-DEM Amazonia (`UNVERIFIED` exact scores).
- **Reported Metric**: `UNVERIFIED`.
- **Constraint on ECHO-SAR**: Core terrain-exclusion algorithm for RQ4 (E8) computed from Copernicus DEM GLO-30.

### [L19] Nobre et al. (2016) — HAND Contour as Inundation Proxy
- **Citation**: A. D. Nobre et al., "HAND contour: a new proxy predictor of inundation extent," *Hydrol. Process.*, vol. 30, no. 2, pp. 320–333, 2016. DOI: [10.1002/hyp.10658](https://doi.org/10.1002/hyp.10658)
- **Claim**: HAND contours provide a physically meaningful upper bound on plausible flood extent, excluding upland radar shadow/dry-sand false positives.
- **Method**: HAND thresholded inundation proxy.
- **Dataset**: River basin flood events (`UNVERIFIED` exact scores).
- **Reported Metric**: `UNVERIFIED`.
- **Constraint on ECHO-SAR**: Constrains E8 to sweep HAND exclusion thresholds (e.g., 5m, 10m, 15m, 20m) and measure omission vs commission trade-off.

### [L20] Pekel et al. (2016) — JRC Global Surface Water
- **Citation**: J.-F. Pekel, A. Cottam, N. Gorelick, and A. S. Belward, "High-resolution mapping of global surface water and its long-term changes," *Nature*, vol. 540, no. 7633, pp. 418–422, 2016. DOI: [10.1038/nature20584](https://doi.org/10.1038/nature20584)
- **Claim**: Multi-decade Landsat water occurrence distinguishes permanent water bodies from seasonal/ephemeral floodwater at 30 m globally.
- **Method**: Expert-system classification of Landsat 5/7/8 archive.
- **Dataset**: Global Landsat archive (`UNVERIFIED` exact scores).
- **Reported Metric**: `UNVERIFIED`.
- **Constraint on ECHO-SAR**: Used in RQ4 (E8) to separate permanent water from *new* flood extent (commission error analysis).

---

## 4. Sen1Floods11 & Flood Benchmark Datasets / Baselines

### [L21] Bonafilia et al. (2020) — Sen1Floods11 Benchmark
- **Citation**: D. Bonafilia, B. Tellman, T. Anderson, and E. Issenberg, "Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1," *IEEE/CVF CVPRW*, pp. 210–211, 2020. DOI: [10.1109/CVPRW50498.2020.00113](https://doi.org/10.1109/CVPRW50498.2020.00113)
- **Claim**: Geographic event-based splits of 4,831 512x512 Sentinel-1/2 chips (including 446 hand-labeled chips across 11 global events) expose domain shift better than random chip splits.
- **Method**: Otsu VH thresholding baseline vs FCNN (ResNet-50).
- **Dataset**: Sen1Floods11 (11 events, 10 m, WGS84).
- **Reported Metric**: `UNVERIFIED` exact IoU/F1 numbers (full text not opened; only Otsu + FCNN comparison confirmed).
- **Constraint on ECHO-SAR**: Primary benchmark for E1–E14; enforces geographic leave-one-event-out (LOEO) evaluation (RQ5, E9–E10).

### [L22] Mateo-García et al. (2021) — WorldFloods Dataset
- **Citation**: G. Mateo-García et al., "Towards global flood mapping onboard low cost satellites with machine learning," *Scientific Reports*, vol. 11, 7249, 2021. DOI: [10.1038/s41598-021-86650-z](https://doi.org/10.1038/s41598-021-86650-z)
- **Claim**: Lightweight CNNs trained on multi-event flood masks generalize across geographies when evaluated on held-out flood events.
- **Method**: Lightweight U-Net / FCNN on Sentinel-2.
- **Dataset**: WorldFloods (`UNVERIFIED` exact scores).
- **Reported Metric**: `UNVERIFIED`.
- **Constraint on ECHO-SAR**: Motivates testing a small, CPU-trainable U-Net baseline in RQ7 (E13–E14) against classical HSBA/change detection.

### [L23] Bountos et al. (2024) — Kuro Siwo Multi-Temporal SAR Benchmark
- **Citation**: I. N. Bountos et al., "Kuro Siwo: 33 billion $m^2$ under the water. A global multi-temporal satellite dataset for rapid flood mapping," *NeurIPS 2024 Datasets & Benchmarks*, arXiv:2311.12056. DOI: [10.48550/arXiv.2311.12056](https://doi.org/10.48550/arXiv.2311.12056)
- **Claim**: Multi-temporal (pre + post) Sentinel-1 GRD/SLC pairs across 43 global flood events substantially improve flood mapping over single-date inputs.
- **Method**: Multi-temporal SAR segmentation benchmark (BlackBench).
- **Dataset**: Kuro Siwo (43 flood events).
- **Reported Metric**: `UNVERIFIED` exact scores.
- **Constraint on ECHO-SAR**: Reinforces RQ2 (bi-temporal/time-series vs single-date) and motivates pairing CDSE pre-flood scenes with Sen1Floods11 events.

### [L24] Ronneberger et al. (2015) — U-Net Architecture
- **Citation**: O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," *MICCAI*, LNCS vol. 9351, pp. 234–241, 2015. DOI: [10.1007/978-3-319-24574-4_28](https://doi.org/10.1007/978-3-319-24574-4_28)
- **Claim**: Symmetric encoder-decoder with skip connections preserves fine spatial boundaries in dense pixel-level segmentation.
- **Method**: Encoder-decoder CNN with skip connections.
- **Dataset**: Methodological.
- **Reported Metric**: N/A.
- **Constraint on ECHO-SAR**: Architecture for the small-CNN baseline in RQ7 (E13–E14), constrained to run on CPU within <15 min on demo subset.

---

## 5. SAR Preprocessing, RTC, & SAR-Optical Fusion

### [L25] Torres et al. (2012) — Sentinel-1 Mission & IW GRD
- **Citation**: R. Torres et al., "GMES Sentinel-1 mission," *Remote Sens. Environ.*, vol. 120, pp. 9–24, 2012. DOI: [10.1016/j.rse.2011.05.028](https://doi.org/10.1016/j.rse.2011.05.028)
- **Claim**: Sentinel-1 Interferometric Wide-swath (IW) C-band SAR provides systematic dual-pol (VV+VH) 250 km swath coverage at ~6–12 day revisit.
- **Method**: TOPSAR IW acquisition mode.
- **Dataset**: Mission specification.
- **Reported Metric**: N/A.
- **Constraint on ECHO-SAR**: Defines our primary sensor geometry (C-band 5.405 GHz, IW GRD 10 m pixel spacing, VV/VH).

### [L26] Small (2011) — Flattening Gamma (RTC)
- **Citation**: D. Small, "Flattening Gamma: Radiometric Terrain Correction for SAR Imagery," *IEEE Trans. Geosci. Remote Sens.*, vol. 49, no. 8, pp. 3081–3093, Aug. 2011. DOI: [10.1109/TGRS.2011.2120616](https://doi.org/10.1109/TGRS.2011.2120616)
- **Claim**: Normalizing backscatter by local illuminated terrain area ($\gamma^0_{\text{RTC}}$) removes topographic radiometric bias that otherwise distorts $\sigma^0$.
- **Method**: Area-integrated DEM-based radiometric terrain flattening.
- **Dataset**: Methodological / SAR scenes.
- **Reported Metric**: N/A.
- **Constraint on ECHO-SAR**: Core theoretical basis for RQ3 (E3–E4) comparing HyP3 GAMMA RTC ($\gamma^0$) vs SNAP vs from-scratch $\sigma^0$/$\gamma^0$ preprocessing.

### [L27] Sanderson et al. (2023) — SAR-Optical Fusion
- **Citation**: J. Sanderson, H. Mao, M. A. M. Abdullah, R. R. O. Al-Nima, and W. L. Woo, "Optimal Fusion of Multispectral Optical and SAR Images for Flood Inundation Mapping through Explainable Deep Learning," *Information*, vol. 14, no. 12, 660, 2023. DOI: [10.3390/info14120660](https://doi.org/10.3390/info14120660)
- **Claim**: Fusing Sentinel-1 SAR with Sentinel-2 NIR/SWIR bands improves flood segmentation when optical imagery is partially cloud-free.
- **Method**: Multi-sensor deep learning fusion + Grad-CAM.
- **Dataset**: Sentinel-1 + Sentinel-2 (`UNVERIFIED` exact scores).
- **Reported Metric**: `UNVERIFIED`.
- **Constraint on ECHO-SAR**: Guides optical NDWI/MNDWI comparison and cloud-free validation in `DATA_PLAN.md` (Sentinel-2 L2A).

---

## 6. Uncertainty Quantification, Conformal Prediction, & Evaluation

### [L28] Angelopoulos & Bates (2023) — Conformal Prediction
- **Citation**: A. N. Angelopoulos and S. Bates, "Conformal Prediction: A Gentle Introduction," *Found. Trends Mach. Learn.*, vol. 16, no. 4, pp. 494–591, 2023. DOI: [10.1561/2200000101](https://doi.org/10.1561/2200000101)
- **Claim**: Distribution-free finite-sample conformal calibration guarantees marginal error/risk bounds without parametric assumptions.
- **Method**: Split conformal prediction & Conformal Risk Control (CRC).
- **Dataset**: Methodological.
- **Reported Metric**: N/A.
- **Constraint on ECHO-SAR**: Theoretical foundation for RQ6 (E11–E12) pixel-level uncertainty calibration.

### [L29] Li, Matgen, & Chini (2024/2025) — Conformal Risk Control for SAR Flood Mapping
- **Citation**: Y. Li, P. Matgen, and M. Chini, "Uncertainty Estimation in SAR-Based Flood Mapping Via Density-Aware Deep Neural Networks," *IEEE IGARSS*, 2024, DOI: [10.1109/IGARSS53475.2024.10642222](https://doi.org/10.1109/IGARSS53475.2024.10642222); and "Quantifying and communicating uncertainty in SAR-based flood mapping via density-aware neural networks and conformal risk control," *IEEE TGRS* (`UNVERIFIED` exact TGRS DOI; IGARSS DOI verified).
- **Claim**: Under event/domain shift, source-calibrated CRC can either violate coverage or produce overly conservative (inflated) flood masks unless excess area is tracked.
- **Method**: Density-aware NN + Conformal Risk Control.
- **Dataset**: Sentinel-1 flood events (`UNVERIFIED` exact scores).
- **Reported Metric**: `UNVERIFIED`.
- **Constraint on ECHO-SAR**: Constrains RQ6 (E11–E12) to report *both* empirical omission risk AND excess predicted area / IoU degradation under cross-event shift.

### [L30] Cheng et al. (2021) — Boundary IoU
- **Citation**: B. Cheng, R. Girshick, P. Dollár, A. C. Berg, and A. Kirillov, "Boundary IoU: Improving Object-Centric Image Segmentation Evaluation," *IEEE/CVF CVPR*, pp. 15334–15342, 2021. DOI: [10.1109/CVPR46437.2021.01508](https://doi.org/10.1109/CVPR46437.2021.01508)
- **Claim**: Standard mask IoU is dominated by interior pixels and insensitive to boundary jaggedness/blurring; Boundary IoU/F-score isolates edge fidelity.
- **Method**: Distance-band boundary IoU / F-score evaluation.
- **Dataset**: Methodological.
- **Reported Metric**: N/A.
- **Constraint on ECHO-SAR**: Directly motivates including **Boundary F-score** in RQ1 and E1–E14 to detect speckle-filter over-smoothing.

---

## 7. Sentinel-1 Ship Detection (CFAR — Future Track Readiness)

### [L31] Greidanus et al. (2017) — SUMO CFAR Ship Detector
- **Citation**: H. Greidanus, M. Alvarez, C. Santamaria, F.-X. Thoorens, N. Kourti, and P. Argentieri, "The SUMO Ship Detector Algorithm for Satellite Radar Images," *Remote Sens.*, vol. 9, no. 3, 246, 2017. DOI: [10.3390/rs9030246](https://doi.org/10.3390/rs9030246)
- **Claim**: K-distribution Constant False Alarm Rate (CFAR) detection with land masking and local background clutter estimation reliably detects vessels in Sentinel-1 GRD.
- **Method**: Multi-stage CFAR + land mask + azimuth ambiguity suppression.
- **Dataset**: Sentinel-1 maritime scenes (`UNVERIFIED` exact scores).
- **Reported Metric**: `UNVERIFIED`.
- **Constraint on ECHO-SAR**: Ensures `echo_sar_core` abstractions (`SceneManifest`, `ProcessedScene`, clutter/thresholding interfaces) remain compatible with future CFAR maritime tracks without refactoring core I/O.
