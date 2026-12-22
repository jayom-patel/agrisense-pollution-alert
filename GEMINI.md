# GEMINI.md — AgriGuard-VS Workspace Rules & Architecture Guide

## 1. Project Overview
- **Project Name:** AgriGuard-VS (Software-Based Agricultural Pollution Alert & Virtual Sensor System)
- **Pilot Region:** Haveli Rural Fringe, Pune, Maharashtra, India (`[73.70, 18.35, 74.10, 18.70]` — `[min_lon, min_lat, max_lon, max_lat]`)
- **Core Philosophy:** Hardware-free "Virtual Sensor" network fusing Earth Observation (Sentinel-5P, Sentinel-2, MODIS/FIRMS), ground telemetry proxies (OpenAQ v3, 25 km radius around Pune), hourly meteorology (Open-Meteo / NASA POWER), and atmospheric/plant-physiological models.
- **Google Earth Engine Project:** `agriculture-alert-system` (configurable via `GEE_PROJECT_ID`).

---

## 2. Target Repository Structure
All new code MUST follow this modular layout:

```text
EDI-PROJECT/
├── GEMINI.md                        # Workspace rules & conventions (this file)
├── .env.example                     # Safe template of all environment variables (committed)
├── .env                             # Local secrets (NEVER committed; gitignored)
├── .gitignore
├── requirements.txt                 # Pinned Python dependencies
├── data/                            # Local CSV time-series, cache, & generated reports
│   ├── haveli_*.csv                 # Backward-compatible time-series datasets
│   └── alert_state.json             # Hysteresis/cooldown state store for alert dispatcher
├── src/
│   ├── __init__.py
│   ├── config.py                    # Env vars, pilot bbox, MIDC/kiln priors, crop sensitivity tables
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── gee_sentinel.py          # Sentinel-5P (NO2, SO2, O3, AER_AI) & Sentinel-2 (NDVI, NDRE, NDMI) + FIRMS/MODIS
│   │   ├── openaq_client.py         # OpenAQ v3 25 km Pune ground proxy + unit/distance metadata
│   │   ├── meteo_client.py          # Open-Meteo & NASA POWER hourly wind (u, theta), PBLH, T, RH
│   │   └── csv_compat.py            # Backward-compatible reader/writer for haveli_*.csv files
│   ├── models/
│   │   ├── __init__.py
│   │   ├── calibration.py           # Trend correlation (r, p-value) aligning µg/m³ ground vs mol/m² column
│   │   ├── plume_forecaster.py      # Module A: 2D Lagrangian/Gaussian advection & 6–24h source attribution
│   │   ├── stomatal_risk_engine.py  # Module B: VPD -> g_s & crop-stage VSURS (0–100)
│   │   └── stress_disentangler.py   # Module C: Lagged (t-3 to t-14d) NDRE vs NDMI stress attribution
│   ├── advisory/
│   │   ├── __init__.py
│   │   ├── action_advisor.py        # Module D: Acid-burn guard, foliar wash, irrigation shift, 48h spray window
│   │   ├── translator.py            # Concise EN / Marathi (मराठी) / Hindi (हिन्दी) advisory templates
│   │   └── alert_dispatcher.py      # Twilio SMS/WhatsApp + dry-run simulator with hysteresis/cooldown
│   └── reporting/
│       ├── __init__.py
│       ├── html_report.py           # Legacy/compatible HTML report builder (haveli_pollution_report.html)
│       └── evidence_ledger.py       # Module E: Audit-ready PDF & JSON Exposure Certificate with SHA-256 hash
├── app/
│   └── Dashboard.py                 # Multi-tab Streamlit dashboard (Cloud Shell CORS-safe)
├── scripts/                         # Optional CLI wrappers / backward-compatible entrypoints
├── generate_report.py               # Root CLI entrypoint generating haveli_pollution_report.html & ledger
└── tests/
    ├── __init__.py
    ├── conftest.py                  # Synthetic Haveli datasets (S5P, S2, OpenAQ, Meteo, FIRMS)
    ├── test_config_and_compat.py
    ├── test_plume_forecaster.py
    ├── test_stomatal_risk.py
    ├── test_stress_disentangler.py
    ├── test_advisory_and_alerts.py
    └── test_evidence_ledger.py
```

---

## 3. Environment Variable & Security Rules
1. **ZERO Hardcoded Secrets:** API keys, tokens, phone numbers, and account SIDs MUST NEVER be hardcoded in Python files, tests, notebooks, or HTML templates.
2. **`.env` + `.env.example`:**
   - Load environment variables centrally in `src/config.py` using `python-dotenv` (`load_dotenv()`).
   - Commit `.env.example` with placeholder values only; keep `.env` in `.gitignore`.
   - Required/optional variables:
     - `GEE_PROJECT_ID=agriculture-alert-system`
     - `OPENAQ_API_KEY=`
     - `NASA_FIRMS_MAP_KEY=` (optional; GEE MODIS/VIIRS fallback available)
     - `TWILIO_ACCOUNT_SID=`
     - `TWILIO_AUTH_TOKEN=`
     - `TWILIO_FROM_NUMBER=`
     - `TWILIO_WHATSAPP_FROM=`
     - `AGRIGUARD_ALERT_MODE=dry_run` (`dry_run` or `twilio`)
     - `AGRIGUARD_DATA_DIR=data`
3. **Graceful Offline Fallback:** All ingestion clients MUST support synthetic/cached CSV fallback when API keys or GEE auth are unavailable (e.g., CI, unit tests, offline demos), clearly tagging data provenance as `live` vs `cached` vs `synthetic`.

---

## 4. Backward Compatibility Rules (`haveli_*.csv` & Legacy Flows)
- Any existing or generated `haveli_*.csv` files (e.g., `haveli_sentinel5p_no2.csv`, `haveli_sentinel2_ndvi.csv`, `haveli_openaq_ground.csv`, `haveli_severity_scores.csv`) MUST remain readable via `src/ingestion/csv_compat.py`.
- Column normalization in `csv_compat.py` must tolerate common date (`date`, `timestamp`, `datetime`), coordinate (`lat`/`latitude`, `lon`/`longitude`), and metric aliases without breaking legacy column names when writing outputs.
- `python generate_report.py` at the repo root MUST continue to produce `haveli_pollution_report.html` (while optionally also exporting the Module E PDF/JSON certificate).

---

## 5. Scientific & Engineering Standards
- **Unit Transparency:** Never mix Sentinel-5P tropospheric column density (`mol/m²`) directly with OpenAQ surface concentration (`µg/m³`) without explicit trend-correlation calibration (`calibrate` / `r`, `p`-value) and a 25 km regional proxy distance disclaimer.
- **Deterministic & Auditable Models:** Physical and agronomic computations (VPD, $g_s$, Gaussian/Lagrangian advection, lagged correlation, SHA-256 canonical JSON hashing) must be deterministic, unit-tested, and free of silent NaN propagation.
- **UI & Cloud Shell Safety:** Run Streamlit with `--server.enableCORS false --server.enableXsrfProtection false` or include `.streamlit/config.toml` defaults compatible with Cloud Shell / reverse proxies.

---

## 6. Standard Setup & Test Commands

### Environment Setup (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

### Run Test Suite (Offline-Safe with Synthetic Fixtures)
```powershell
pytest -v
pytest --tb=short -q
```

### Run Dashboard & Report Generation
```powershell
streamlit run app/Dashboard.py --server.enableCORS false --server.enableXsrfProtection false
python generate_report.py
```
