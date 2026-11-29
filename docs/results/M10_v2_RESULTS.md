# M10 v2 Full-Scale Validation Results (`docs/results/M10_v2_RESULTS.md`)

**Config Hash**: `d9bc64d0f9` | **Compute Tier**: Tier A (CPU)  
**Datasets**:
- **Sen1Floods11 (`HandLabeled`)**: `446` chips across `11` events (`Bolivia, Ghana, India, Mekong, Nigeria, Pakistan, Paraguay, Somalia, Spain, Sri-Lanka, USA`), with cached Copernicus DEM GLO-30 and `JRCWaterHand`. `111/446` chips (`24.9%`) are near-empty (`< 0.5%` positive).
- **Kuro Siwo (`test_GRD` OOD)**: `24` chips (event `118`, `CC-BY-4.0`).
- **UrbanSARFloods (`testing_case_orig` OOD)**: `5` 512×512 windows across `20210727_Weihui` (3) and `20230609_NovaKakhovka` (2), `CC-BY-4.0`.

---

## 1. Sen1Floods11 Pooled Event-Level Summary ($N=11$ Events, 95% Event Bootstrap CI)

| Method Pipeline | Event IoU [95% CI] | Event F1 [95% CI] | Boundary F1 (2 px) | Mean FA Area ($\text{km}^2$/event) |
|---|---|---|---|---|
| `static_db+none` | **0.5021 [0.3819, 0.6204]** | **0.6419 [0.5179, 0.7550]** | **0.3768** | **54.8198** |
| `kittler_illingworth+gamma_map` | 0.3521 [0.2415, 0.4831] | 0.4901 [0.3709, 0.6205] | 0.3469 | 59.7817 |
| `hsba+refined_lee` | 0.3409 [0.2369, 0.4627] | 0.4804 [0.3669, 0.6041] | 0.3477 | 121.7495 |
| `otsu+none` | 0.2742 [0.1936, 0.3686] | 0.4104 [0.3179, 0.5172] | 0.2727 | 176.4428 |
| `otsu+refined_lee` | 0.2722 [0.1923, 0.3660] | 0.4078 [0.3110, 0.5148] | 0.2908 | 204.1849 |
| `otsu+gamma_map` | 0.2598 [0.1778, 0.3590] | 0.3907 [0.2930, 0.5020] | 0.2978 | 208.6140 |
| `hsba+refined_lee+terrain` | 0.2313 [0.1415, 0.3394] | 0.3474 [0.2366, 0.4775] | 0.3054 | 101.3051 |

**Key Negative / Reversal Finding**:
- Unlike the $N=5$ demo subset in v1, full 11-event evaluation shows **all adaptive bimodal thresholders (`otsu`, `hsba`, `kittler_illingworth`) perform significantly worse than fixed `static_db`** because `24.9%` of chips are near-empty (`<0.5%` flood) and unimodal dry-land chips cause bimodal thresholders to hallucinate `122–209 km²` of false-alarm water per event.
- Adding `JRCWaterHand` + `HAND` exclusion (`hsba+refined_lee+terrain`) lowers IoU (`0.3409 -> 0.2313`) because Sen1Floods11 `LabelHand` includes permanent river channels inside class `1`.

---

## 2. Full 11-Event LOEO & External OOD Generalization

- **Full 11-Event LOEO**: Selects `static_db+none` on all 11 folds; **Mean Held-Out Event IoU = `0.5021`**.
- **Kuro Siwo OOD** (`24` chips, event `118`, `static_db+none`): `IoU = 0.5303`, `F1 = 0.6931`, `Boundary F1 (1/2/3/5 px) = 0.1905 / 0.2474 / 0.2936 / 0.3764`, `FA = 13.4182 km²`.
- **UrbanSARFloods OOD** (`static_db+none`):
  - `20210727_Weihui` (3 windows): `IoU = 0.5583`, `F1 = 0.7165`, `Recall = 0.5673` (`43.27%` omission on urban flood), `Boundary F1 (1/2/3/5 px) = 0.0811 / 0.1251 / 0.1607 / 0.2116`.
  - `20230609_NovaKakhovka` (2 windows): `IoU = 0.5243`, `F1 = 0.6879`, `Boundary F1 (1/2/3/5 px) = 0.3171 / 0.4011 / 0.4492 / 0.5245`.

---

## 3. Statistics v2 (Mixed-Effects, Holm-Wilcoxon, Bayesian Signed-Rank, Power, Spatial Block Bootstrap)

- **Random-Intercept LMM** (`iou ~ method + (1 | event)`, `ICC = 0.7766`): Every adaptive method is below `static_db+none` (`Δ = -0.1500` to `-0.2708`, all `p_holm <= 2e-5`).
- **Paired Wilcoxon (Holm) & Bayesian Signed-Rank** (`ROPE = 0.01`):
  - `kittler_illingworth+gamma_map` vs `static_db`: `p_holm = 0.0098`, `r = -0.8485`, `P(static_db > KI) = 0.8856`.
  - `hsba+refined_lee` vs `static_db`: `p_holm = 0.0059`, `r = -0.9394`, `P(static_db > HSBA) = 0.9230`.
  - `otsu+refined_lee` vs `static_db`: `p_holm = 0.0059`, `r = -1.0000`, `P(static_db > Otsu) = 0.9869`.
- **Power Analysis** ($\Delta\text{IoU} = 0.05$, $\alpha = 0.05$, $80\%$ power): Observed between-method diff $\text{SD}$ requires **`45–86` events** (current $N=11$ is underpowered for small $\Delta = 0.05$ effects).
- **Spatial Block Bootstrap** (`Sri-Lanka_534068`, variogram-justified block size = `30 px` / `300 m`): `IoU = 0.9858 [0.9803, 0.9903]`.

---

## 4. Label-Noise Ceiling (`docs/figures/v2_event_iou_ceiling_d9bc64d0f9.png`)

- **±1 px Boundary Jitter Oracle**: `IoU = 0.8194` (`dilate_1px = 0.8295`, `erode_1px = 0.8093`).
- **±2 px Boundary Jitter Oracle**: `IoU = 0.7059` (`dilate_2px = 0.7224`, `erode_2px = 0.6894`).
- **Boundary Tolerance Sweep (`hsba+refined_lee`)**: `Boundary F1 (0/1/2/3/5 px) = 0.1152 / 0.2888 / 0.3622 / 0.4022 / 0.4499`.

![Event IoU vs Label-Noise Ceiling](../figures/v2_event_iou_ceiling_d9bc64d0f9.png)
