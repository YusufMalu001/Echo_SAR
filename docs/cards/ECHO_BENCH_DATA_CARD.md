# ECHO-Bench v2.0.0 Data Card

- **Version**: `2.0.0` (`benchmarks/echo_bench/splits.json`)
- **Primary In-Distribution Split**: Sen1Floods11 `HandLabeled` (`446` chips across `11` flood events: `Bolivia, Ghana, India, Mekong, Nigeria, Pakistan, Paraguay, Somalia, Spain, Sri-Lanka, USA`), paired with `JRCWaterHand` and cached Copernicus DEM GLO-30.
- **Training-Only Weak Split**: Sen1Floods11 `WeaklyLabeled` (`40`-chip subset, `seed=42`, `manifests/v2/sen1floods11_weak_train.json`), never pooled with hand labels.
- **External OOD Splits**:
  - `Kuro Siwo` (`24` chips from `test_GRD/shard-00000.tar`, `seed=42`, `CC-BY-4.0`, `manifests/v2/kuro_siwo_ood.json`)
  - `UrbanSARFloods` (`5` 512×512 windows across `20210727_Weihui` & `20230609_NovaKakhovka`, `seed=42`, `CC-BY-4.0`, `manifests/v2/urbansarfloods_ood.json`)
- **Metric Policy**: Event-pooled IoU/F1 primary; chip-level IoU gated at `>= 0.5%` positive area (reporting false-alarm $\text{km}^2$ for near-empty chips); Boundary F1 at `1, 2, 3, 5 px`.
