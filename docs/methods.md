# AgriSense — Reproducible Methods Notes (For Research Paper)

## 1. Study Area & Data Constraints
- **Target Region:** Rural-fringe agricultural belts of Haveli taluka, Pune district, Maharashtra, India (`[73.70, 18.35, 74.10, 18.70]`), excluding the PMC/PCMC urban core via an automated **ESA WorldCover (`ESA/WorldCover/v200`)** cropland fraction gate (`>=15%` cropland).
- **Sentinel-5P Resolution & Column Semantics:** `COPERNICUS/S5P/OFFL/L3_NO2` (`tropospheric_NO2_column_number_density`) has a native TROPOMI footprint of ~5.5 × 3.5 km (resampled in GEE). Column density (`mol/m²`) is never treated as surface concentration (`µg/m³`) without trend calibration or downscaling. Missing or cloud-gapped observations are tagged `unknown`, never `clean`.
- **Inferred vs. Measured Watch Signals:** Acid deposition and leaf-level ozone stress are **inferred watch-level risks** from column `SO2`, total-column `O3`, and VPD-modulated stomatal conductance ($g_s$), never direct ground measurements.

---

## 2. Core Algorithmic Modules

### F1 — Phenology-Weighted Cumulative Crop Pollution Stress Index (`PW-CPSI`) & `VSURS`
- **Stomatal Conductance Proxy ($g_s \in [0, 1]$):** Computed from hourly air temperature $T$ (°C) and relative humidity $RH$ (%) via Tetens VPD:
  $$\text{VPD} = 0.6108 \exp\!\left(\frac{17.27 T}{T + 237.3}\right)\left(1 - \frac{RH}{100}\right)$$
  combining diurnal light opening, crop-specific thermal response, and VPD stomatal closure (`src/models/stomatal_risk_engine.py`).
- **Cumulative Phenology Index (`agrisense/fusion/pw_cpsi.py`):**
  $$\text{PW-CPSI} = \text{clip}\!\left(\frac{100}{1.15 N} \sum_{d=1}^{N} w(\text{stage}_d)\, E_d,\; 0,\; 100\right)$$
  where $E_d$ fuses normalized `NO2`, `AER_AI`, and active fire flags, and $w(\text{stage}_d)$ comes from `rules/crops_and_stages.yaml`. All outputs are labeled `is_indicative = True` with bounded uncertainty.

### F2 — Field-Scale Exposure Downscaler (`agrisense/fusion/downscaler.py`)
- L2-regularized Ridge fusion predicting surface $\text{NO}_2$ ($\mu\text{g/m}^3$) from S5P column density, 10 m wind speed, boundary layer height (`PBLH`), and WorldCover built-up fraction.
- Reports 90% prediction intervals widened monotonically by cloud fraction and satellite availability (`cloud_gap_confidence`), evaluated via Leave-One-Station-Out Cross-Validation (LOSO-CV) against Raw-S5P, Nearest-Station, and IDW baselines.

### F3 — Pollution-Aware Operation Window Optimiser (`PAOW`, `agrisense/dss/paow.py`)
- Evaluates 48 hourly meteorological steps across 5 operations (`pesticide_spray`, `foliar_fertilizer`, `leaf_wash`, `soil_fertilizer`, `irrigation`) jointly enforcing drift wind limits, rain-fastness (`1h`/`4h`/`6h`), ventilation index ($u \times \text{PBLH}$), leaf-wetness fungal risk, plume load, and crop-stage guards. Quantifies avoided waste (`INR/ha`, `L/ha` water) against typical midday spraying (`11:00–15:00 IST`).

### F4 — Wash-or-Wait Counterfactual Engine (`agrisense/dss/wash_or_wait.py`)
- Compares 24h forecast precipitation against `rain_washoff_threshold_mm` (`4.0 mm`) and crop-stage wetting blocks (`Flowering/Pollination`, `Fruiting/Maturity`), recommending rain-wait over manual washing (`450 L/ha`) whenever rain suffices.

### F5 — Wind-Driven Smoke Time-of-Arrival & Plot-Edge Alerts (`src/models/plume_forecaster.py`, `agrisense/fusion/smoke_arrival.py`)
- Propagates upwind MIDC, brick-kiln, and FIRMS thermal sources through hourly wind vectors $(u_t, \theta_t)$ and PBLH-modulated Gaussian lateral spread ($\sigma_y$) over 6–24 hours, emitting arrival ETA, plot-edge compass bearing (e.g., `NW edge`), and strict alternatives-first no-burn messaging.

### F6 — Rule-Grounded Vernacular + Safety Verifier (`agrisense/i18n/verifier.py`)
- Separates deterministic safety atoms (label/KVK override, spray pause, irrigation shift, time windows, no-burn reminder) from text rendering, rejecting any candidate output that drops a safety atom or introduces banned dose/brand patterns, falling back deterministically to vetted EN/HI/MR YAML templates with browser Web Speech TTS (`mr-IN` -> `hi-IN`).

### F7 & F8 — DPDP Feedback Loop & K-Anonymous KVK View
- Feedback records (`agrisense/delivery/feedback.py`) pseudonymize farmer identifiers via salted SHA-256 and support explicit deletion. Weekly non-emergency alert budgets prevent fatigue while allowing `EMERGENCY` alerts through. Village/FPO views (`agrisense/reports/community_view.py`) enforce $k \ge 3$ anonymity.
