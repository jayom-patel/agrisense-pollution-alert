# AgriSense — Invention & IP Log (Not Legal Advice)

## 1. Dated Design Milestones
| Date | Milestone | Commit / Artifact |
|---|---|---|
| 2026-12-04 | Initial AgriGuard-VS 5-module architecture: Lagrangian plume ETA, VPD-stomatal VSURS, NDRE/NDMI disentangler, EN/MR/HI countermeasures, SHA-256 Exposure Certificate | `src/`, `app/Dashboard.py`, `generate_report.py` |
| 2026-12-05 | AgriSense P0–P3 extensions: GeoJSON polygon + WorldCover gate + 3×3 NDVI zoning, `PW-CPSI`, `PAOW` waste quantification, Wash-or-Wait, Safety Verifier + Web Speech TTS, DPDP alert budget, k-anonymous KVK view | `agrisense/`, `api/main.py`, `rules/*.yaml`, `i18n/*.yaml` |

## 2. Novelty Boundary (What We Do NOT Claim)
- Individual components—Sentinel-5P NO2, Sentinel-2 NDVI, SMS weather alerts, wind/rain spray thresholds, or seasonal AOT40 indices—are known prior art and are **not** claimed individually.

## 3. Potentially Defensible Pipeline Combination (Technical Effect Framing)
To address India Patents Act Section 3(k) (software/algorithms *per se* exclusions), framing emphasizes the **coupled physical-sensor & safety-constrained technical process**:
1. Receiving a user-defined plot GeoJSON geometry and gating it via automated multi-satellite data availability and ESA WorldCover cropland composition;
2. Fusing coarse satellite column observations, meteorological boundary-layer vectors, and sparse ground telemetry with provenance-tagged uncertainty intervals;
3. Computing a phenology-weighted cumulative biological stress index (`PW-CPSI` / stomatal conductance $g_s$) and directional smoke arrival edge;
4. Generating a stage- and stagnation-constrained set of operation windows with counterfactual wash-vs-rain water savings;
5. Enforcing deterministic safety-atom verification before rendering spoken vernacular audio (`mr-IN`/`hi-IN`) and budget-constrained delivery.

## 4. Pre-Filing Checklist
- [ ] Formal prior-art search on Google Patents, Espacenet, and IPO InPASS.
- [ ] Consult registered patent attorney regarding provisional filing **before** public repository release or arXiv/conference preprint.
