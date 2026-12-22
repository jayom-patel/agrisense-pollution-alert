# AgriSense — Evaluation Protocols & Results Templates

## 1. Technical Validation (Offline / Reproducible)
Run `python scripts/reproduce_paper_figures.py` to populate `data/paper_reproduction_summary.json`.

### 1.1 F2 Downscaler Leave-One-Station-Out CV
| Model | RMSE (µg/m³) | MAE (µg/m³) | R² | 90% Interval Coverage |
|---|---:|---:|---:|---:|
| AgriSense Ridge Downscaler | *see `reproduce_paper_figures.py`* | | | |
| Baseline: Raw S5P Linear | | | | |
| Baseline: Nearest Station | | | | |
| Baseline: IDW Spatial | | | | |

### 1.2 F3 PAOW 12-Month Back-Test
- Dataset: 52 two-day windows across 365 days of Pune/Haveli diurnal + monsoon meteorology (`scripts/backtest_paow.py`).
- Metrics recorded: fraction of typical midday spray hours (`11:00–15:00 IST`) flagged as unsafe, cumulative avoided input waste (`INR/ha`), and water saved (`L/ha`).

### 1.3 F1 Sensitivity & Module C Stress Disentanglement
- Stage-weight perturbation (`-20%`, `0%`, `+20%`) reported via `run_stage_weight_sensitivity()`.
- Synthetic false-alarm stress tests (`tests/test_stress_disentangler.py`): verifies drought (`NDMI` drop first) does not trigger false pollution phytotoxicity alarms.

### 1.4 F6 Safety Verifier Fuzz Audit
- Tested across >= 288 crop × growth-stage × rain-fastness × unknown-data × language (`en`, `hi`, `mr`) combinations (`tests/test_p1_mvp.py`), verifying 0% dropped safety atoms and 100% rejection of banned dose/brand patterns.

---

## 2. Human-Centred Field Pilot Protocol (Requires Ethics Approval)
- **Sample:** 15–30 smallholder farmers in Haveli taluka (4–6 weeks), informed consent in Marathi under DPDP Act 2023.
- **Arms:** (A) Voice-first (`mr-IN` TTS / WhatsApp audio) vs. Text-only; (B) Vetted template vs. Verifier-checked LLM rephrasing.
- **Metrics:**
  - 24-hour action recall & teach-back comprehension score (0–5)
  - Self-reported compliance & trust (5-point Likert)
  - System Usability Scale (SUS, 0–100)
  - Weekly alerts received per farmer & perceived alert fatigue
