# VERIFY.md — Unverified External Schemas, Datasets, and Agronomic Assumptions

Per **§0 Rule 4**, every external API field, satellite collection detail, threshold, and localized string that could not be verified live against credentials or reviewed by a domain expert is tracked below instead of being silently assumed.

---

## 1. Live Earth Observation & Satellite APIs (Google Earth Engine / NASA FIRMS)
| Item | Current Assumption in Code | Status | Action Required |
|---|---|---|---|
| **Sentinel-5P Collection** | `COPERNICUS/S5P/OFFL/L3_NO2` (band `tropospheric_NO2_column_number_density`, ~5.5 × 3.5 km native, ~1.1 km resampled in GEE) + `NRTI` for `SO2`, `O3`, `AER_AI` | **UNVERIFIED LIVE** (no GEE auth in local test run) | Authenticate GEE (`earthengine authenticate`) and run live query over Haveli to verify `OFFL` vs `NRTI` latency and band null rates. |
| **GEE `FIRMS` vs NASA FIRMS API** | GEE `FIRMS` collection (`T21` band) is believed to be MODIS-only (~1 km); NASA FIRMS API (`VIIRS_SNPP_NRT`) provides 375 m detections | **UNVERIFIED LIVE** | Verify GEE `FIRMS` sensor composition and test `VIIRS_SNPP_NRT` CSV columns (`latitude`, `longitude`, `frp`) with a live `NASA_FIRMS_MAP_KEY`. |
| **ESA WorldCover (`ESA/WorldCover/v200`)** | Class `40` = Cropland, Class `50` = Built-up under band `Map` | **UNVERIFIED LIVE** | Confirm `ESA/WorldCover/v200` `frequencyHistogram()` keys (`"40"`, `"50"`) return strings vs ints in live `getInfo()`. |
| **Sentinel-2 SR (`COPERNICUS/S2_SR_HARMONIZED`)** | `SCL` classes `4,5,6,7` retained; `B8`, `B4`, `B5`, `B11` used for NDVI/NDRE/NDMI | **UNVERIFIED LIVE** | Run live Haveli query to measure cloud-gap rate during monsoon/post-monsoon months. |

---

## 2. Live Ground Air-Quality & Weather APIs
| Item | Current Assumption in Code | Status | Action Required |
|---|---|---|---|
| **OpenAQ v3 Response Shape** | `/v3/locations` (`coordinates`, `sensors[].parameter.name`, `sensors[].parameter.units`) and `/v3/sensors/{id}/days` (`period.datetimeFrom.utc`, `value`) | **UNVERIFIED LIVE** (no `OPENAQ_API_KEY` set) | Test with a live `OPENAQ_API_KEY` within 25 km of Pune (`18.525, 73.90`) and verify whether `distance` is returned directly or computed via Haversine. |
| **OpenAQ Unit Normalization** | `normalize_aq_unit()` converts `ppm`/`ppb` to `µg/m³` using 25 °C, 1 atm ideal gas volume | **PARTIALLY VERIFIED** | Verify actual `units` strings returned by Pune CPCB/MPCB sensors in OpenAQ v3 (`ppm`, `ppb`, `µg/m³`). |
| **Open-Meteo `boundary_layer_height`** | Requested in `hourly=` on `/v1/forecast`; code fills missing values with `650.0 m` | **UNVERIFIED LIVE** (offline test env) | Verify `boundary_layer_height` availability and non-null coverage for Pune coordinates on Open-Meteo. |

---

## 3. Thresholds, Agronomic Rules & Language Sign-Off
| Item | Current Assumption in Code | Status | Action Required |
|---|---|---|---|
| **Crop & Growth-Stage Weights** | Defined in `rules/crops_and_stages.yaml` (`reviewed_by: UNREVIEWED_DRAFT`) | **NEEDS KVK / AGRONOMIST REVIEW** | Have a Marathi-speaking agronomist / KVK Pune officer review and sign off each crop weight and wetting-risk flag. |
| **Sentinel-5P Column Thresholds** | `background / elevated / severe` anchors in `rules/thresholds.yaml` | **UNVERIFIED REGIONAL CALIBRATION** | Calibrate column-to-surface percentiles across ≥12 months of Haveli S5P + Pune CPCB/OpenAQ archives. |
| **Acid Deposition & Ozone Watch** | Inferred from column `SO2` and total-column `O3` | **INFERRED WATCH ONLY** | Never claim measured surface acid rain or surface O3; keep labeled `inferred` watch-level risk. |
| **Rain Wash-Off & Cost Constants** | `rain_washoff_threshold_mm: 4.0`, `manual_wash_water_l_per_ha: 450.0`, `estimated_spray_cost_inr_per_ha: 1450.0` | **UNREVIEWED_DRAFT** | Validate against peer-reviewed foliar wash-off studies and local Haveli input costs. |
| **Marathi & Hindi Translations** | `i18n/mr.yaml`, `i18n/hi.yaml`, and `translator.py` / `disaster_alerts.py` | **NEEDS NATIVE SPEAKER REVIEW** | Native Marathi and Hindi review required before any farmer pilot. |
