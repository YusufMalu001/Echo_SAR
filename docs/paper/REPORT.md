# ECHO-SAR v2.0.0: Event-Level Evaluation, Physics-Aware Multi-Class Detection, Shift-Robust Conformal Uncertainty, and Operational Flood Impact

**Author**: Yusuf Malu Bhai Wala (`YusufMalu001`)  
**Repository**: `https://github.com/YusufMalu001/Echo_SAR` (`v2.0.0`)

---

## Abstract
Sentinel-1 Synthetic Aperture Radar (SAR) enables all-weather flood mapping, yet common evaluation practices—averaging chip-level Intersection over Union (IoU) across near-empty scenes, pooling hand and weak labels, ignoring double-bounce flooded vegetation and corner-reflector urban floods, and assuming pixel exchangeability—produce misleading rankings and brittle uncertainty bounds. We present **ECHO-SAR v2.0.0** and **ECHO-Bench**, a reproducible Tier A platform evaluating 446 hand-labeled Sen1Floods11 chips across 11 events alongside external out-of-distribution (OOD) sets (`Kuro Siwo`, `UrbanSARFloods`). Under pooled event-level metrics, fixed `static_db` (`IoU = 0.5021 [0.3819, 0.6204]`) outperforms adaptive bimodal thresholders (`0.2313–0.3521`, Holm-corrected `p < 0.01`) because `24.9%` (`111/446`) of chips are near-empty (`< 0.5%` flood). Open-water thresholding misses `31.33%` of flooded vegetation and `83.98%` of flooded urban areas. Under cross-event shift, `K=2` chip target-event recalibration restores conformal coverage to `0.9102 [0.8786, 0.9385]`. A hydrologic connectivity filter cuts false positives by `35.57%` with `0.88%` recall loss, and a fast-path service replays historic events within `3.001 h` of satellite acquisition (`1.32–2.12 s` processing).

## 1. Related Work
- **Benchmarks & Datasets**: Sen1Floods11 (Bonafilia et al., CVPRW 2020), Kuro Siwo (Bountos et al., NeurIPS 2024), UrbanSARFloods (Zhao et al., CVPRW 2024), MMFlood (Montello et al., 2022).
- **Classical & Physics-Based SAR**: Otsu (1979), Kittler-Illingworth (1986), HSBA (Chini et al., 2017), speckle filtering (Lee 1980, Lopes et al. 1990 Gamma-MAP), HAND (Nobre et al., 2011), FwDET v2.0 (Cohen et al., NHESS 2019).
- **Uncertainty Under Shift**: Split Conformal (Vovk et al., 2005), Weighted CP (Tibshirani et al., NeurIPS 2019), Adaptive Conformal Inference (Gibbs & Candès, NeurIPS 2021), Conformal Risk Control (Angelopoulos et al., ICLR 2024).

## 2. Problem Statement & Metric Policy
We diagnose `Pakistan_43105` (`IoU = 0.0005` in v1): it contains `271/261,675` (`0.1036%`) flood pixels, `0.00%` JRC permanent-water FP overlap, `+0.0010` max registration shift IoU gain, and `0-day` S1/S2 gap. Unsupervised bimodal thresholding collapses on unimodal dry-land backscatter (`5.4001 km²` false alarms). ECHO-SAR v2 adopts **pooled event-level IoU/F1** as primary, gates chip-level IoU at `>= 0.5%` positive area (reporting false-alarm $\text{km}^2$ for near-empty chips), and reports Boundary F1 at `1, 2, 3, 5 px`.

## 3. Datasets & Canonical Taxonomy
- **Sen1Floods11 HandLabeled**: `446` chips across `11` events, paired with `JRCWaterHand` and cached Copernicus DEM GLO-30.
- **Sen1Floods11 WeaklyLabeled**: `40` training-only chips (`seed=42`), never pooled with hand labels.
- **External OOD**: `Kuro Siwo` (`24` chips, `CC-BY-4.0`) and `UrbanSARFloods` (`5` windows across `Weihui` and `NovaKakhovka`, `CC-BY-4.0`).
- **5-Class Taxonomy**: `{non_flood, open_flood_water, flooded_vegetation, flooded_urban, permanent_water}`, with explicit lossiness documented in `docs/data/TAXONOMY_MAP.md`.

## 4. Methods & Statistical Protocol
- **Classical & Multi-Class**: `static_db`, `otsu`, `kittler_illingworth`, `hsba`, CFAR bright-flood detector, `GBDT` (13 physics features), and `MultiClassFloodUNet`.
- **Statistics v2**: Event-level bootstrap CIs, variogram-justified spatial block bootstrap (`range = 30 px` on `Sri-Lanka_534068`), random-intercept mixed-effects model (`ICC = 0.7766`), Holm-Wilcoxon, Bayesian signed-rank, power analysis (`45–86` events for $\Delta\text{IoU} = 0.05$), and `±1 px` boundary-jitter label-noise ceiling (`IoU = 0.8194`).

## 5. Results & Ablations
- **Full 11-Event Sen1Floods11**: `static_db+none` (`0.5021 [0.3819, 0.6204]`) beats `kittler_illingworth+gamma_map` (`0.3521`), `hsba+refined_lee` (`0.3409`), and `otsu+refined_lee` (`0.2722`). OOD transfer of `static_db+none` reaches `0.5303` (`Kuro Siwo`) and `0.5583` / `0.5243` (`UrbanSARFloods` `Weihui` / `NovaKakhovka`).
- **What Thresholds Miss (E15–E18)**: `static_db` misses `31.33% [21.72%, 41.23%]` of `flooded_vegetation` and `83.98% [70.67%, 96.01%]` of `flooded_urban`. Adding `ratio_diff` boosts GBDT `open_flood_water` LOEO IoU from `0.1517` to `0.4361`; WorldCover `Built-up (50)` scores `0.0338` IoU (`79.90%` omission).
- **Uncertainty Under Shift (E28–E31)**: $K=2$ chip target recalibration achieves `0.9102 [0.8786, 0.9385]` coverage; Weighted CP reaches `0.9323` on `Kuro Siwo` OOD; source-calibrated CRC violates `FNR <= 0.10` on `54.55%` of events; `ensemble_disagreement` achieves lowest AURC (`0.1019`); active learning beats random at $K=5, 10, 20$ (`+0.0308` to `+0.1086` IoU).
- **Hydrology & India Case Study (E32–E34)**: Connectivity filtering reduces FPs by `35.57%` with `0.88%` recall loss. `India_Assam` (`STRONG` ref) estimates `2,089 [187, 3,853]` exposed people; `India_Bihar` (`WEAK` ref) estimates `42,141 [36,788, 47,128]`. FwDET depth (`UNVALIDATED`) shifts from `0.1827 m` to `1.6659 m` under `5m` DEM noise.
- **Service & ECHO-C (E35–E40)**: Fast path processes chips in `1.32–2.12 s` (`3.001 h` acq-to-map incl. 3.0 h NRT downlink). Under ECHO-C, `gbdt` (`0.4823`) and `static_db` (`0.3954`) lead robustness; top-200 failure chips are dominated by `wind_roughened_water` (`62.0%`), `vegetation` (`14.0%`), and `near_empty` (`11.0%`).

## 6. Limitations, Ethics, & Reproducibility
- **Limitations**: Tier A CPU scope (M12 temporal HMM/BOCPD and M13 Tier B 16 GB GPU foundation models are pending); FwDET depths are `UNVALIDATED`; power analysis shows `45–86` events are needed for $\Delta\text{IoU} = 0.05$.
- **Ethics**: Dual-use, misinterpretation of uncalibrated depth/weak labels, and operational over-reliance risks are mitigated by explicit `UNVALIDATED` / `WEAK` flags and ensemble uncertainty bars.
- **Reproducibility**: `make reproduce-v2` regenerates benchmark and test verification deterministically (`seed=42`).
