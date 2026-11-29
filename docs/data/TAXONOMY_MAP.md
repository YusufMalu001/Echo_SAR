# ECHO-SAR Multi-Class Flood Taxonomy Mapping (`docs/data/TAXONOMY_MAP.md`)

**Canonical M11 Taxonomy (`echo_sar_core.detect.taxonomy`)**:
- `-1`: `ignore` (NoData / Cloud / Invalid)
- `0`: `non_flood`
- `1`: `open_flood_water`
- `2`: `flooded_vegetation`
- `3`: `flooded_urban`
- `4`: `permanent_water`

---

## Dataset-to-Taxonomy Mapping & Lossiness Audit

| Dataset | Raw Classes | Mapping to Canonical Taxonomy | Lossy? | Notes |
|---|---|---|---|---|
| **Sen1Floods11 (`HandLabeled`)** | `-1`: Ignore, `0`: Non-water, `1`: Water | `-1 -> -1`; `0 -> 0 (non_flood)`; `1 & JRC==1 -> 4 (permanent_water)`; `1 & JRC==0 -> 1 (open_flood_water)` | **YES (Lossy)** | `LabelHand` does not separate flooded vegetation or flooded urban from open water, and `1` includes permanent water unless `JRCWaterHand` is subtracted. |
| **Sen1Floods11 (`WeaklyLabeled`)** | `-1`: Ignore, `0`: Non-water, `1`: Water | `-1 -> -1`; `0 -> 0`; `1 -> 1 (open_flood_water)` | **YES (Lossy)** | Derived from Otsu/NDWI thresholds; misses double-bounce flooded vegetation and urban corner-reflector floods. **Training-only.** |
| **Kuro Siwo (`Webdataset`)** | `0`: No Water, `1`: Permanent Water, `2`: Flood (`valid_mask=0 -> -1`) | `0 -> 0 (non_flood)`; `1 -> 4 (permanent_water)`; `2 -> 1 (open_flood_water)` (or `2`/`3` if stratified by ESA WorldCover) | **YES (Lossy)** | Distinguishes permanent water from event flood, but does not natively split `flood` into open vs. vegetation vs. urban without auxiliary land cover. |
| **UrbanSARFloods (`v1`)** | `0`: Non-flood, `1`: Open flood, `2`: Urban flood (plus nodata) | `0 -> 0 (non_flood)`; `1 -> 1 (open_flood_water)`; `2 -> 3 (flooded_urban)` | **Partial (Lossy for veg/perm)** | Explicitly separates urban flood from open flood, but does not separate `flooded_vegetation` or `permanent_water` natively. |
| **MMFlood** | `0`: Non-flood, `1`: Flood (EMS polygons) | `0 -> 0`; `1 -> 1 (open_flood_water)` | **YES (Lossy)** | Binary EMS flood mask; no vegetation/urban/permanent-water split. |
