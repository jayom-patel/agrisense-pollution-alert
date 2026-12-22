"""F1-lite: Phenology-Weighted Cumulative Crop Pollution Stress Index (PW-CPSI)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from agrisense.provenance import ProvenanceMeta, map_source_to_provenance
from agrisense.rules_loader import get_crop_rules, get_threshold_rules


@dataclass(frozen=True)
class PWCPSIResult:
    crop: str
    growth_stage: str
    window_days: int
    cpsi_score: float  # 0-100 normalized
    stress_band: str   # "Low" | "Moderate" | "High" | "Severe" | "Unknown"
    trend: str         # "rising" | "stable" | "falling" | "unknown"
    stage_weight_applied: float
    indicative_yield_at_risk_pct: Tuple[float, float]
    is_indicative: bool
    uncertainty_note: str
    provenance: ProvenanceMeta

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["provenance"] = self.provenance.to_dict()
        return d


def _normalize_daily_exposure(row: pd.Series, thresholds: Dict[str, object]) -> float:
    """Compute dimensionless daily multi-pollutant exposure E_d in [0, 1.5]."""
    s5p_cfg = thresholds["sentinel5p"]  # type: ignore[index]
    no2_bg = float(s5p_cfg["no2_mol_m2"]["background"])  # type: ignore[index]
    no2_sev = float(s5p_cfg["no2_mol_m2"]["severe"])     # type: ignore[index]
    aer_bg = float(s5p_cfg["aer_ai"]["background"])      # type: ignore[index]
    aer_sev = float(s5p_cfg["aer_ai"]["severe"])         # type: ignore[index]

    no2_val = float(row.get("no2_mol_m2", no2_bg) or no2_bg)
    aer_val = float(row.get("aer_ai", aer_bg) or aer_bg)
    fire_flag = 1.0 if float(row.get("fire_count", 0.0) or 0.0) > 0.0 else 0.0

    e_no2 = float(np.clip((no2_val - no2_bg) / max(1e-9, no2_sev - no2_bg), 0.0, 1.4))
    e_aer = float(np.clip((aer_val - aer_bg) / max(1e-9, aer_sev - aer_bg), 0.0, 1.4))
    # Weighted multi-source daily load: NO2 column + Aerosol smoke/dust + active fire bump
    return float(np.clip(0.50 * e_no2 + 0.35 * e_aer + 0.15 * fire_flag, 0.0, 1.5))


def compute_pw_cpsi(
    exposure_df: pd.DataFrame,
    crop: str = "Tomato",
    growth_stage: str = "Flowering/Pollination",
    window_days: int = 14,
    raw_provenance: str = "synthetic",
    stage_series: Optional[List[str]] = None,
) -> PWCPSIResult:
    """Compute Phenology-Weighted Cumulative Crop Pollution Stress Index (0-100).

    CPSI = sum_{d} w(stage_d) * E_d normalized by window length, with an indicative
    yield-at-risk range and explicit uncertainty/provenance metadata.
    """
    prov = map_source_to_provenance(raw_provenance)
    if exposure_df.empty:
        return PWCPSIResult(
            crop=crop,
            growth_stage=growth_stage,
            window_days=window_days,
            cpsi_score=0.0,
            stress_band="Unknown",
            trend="unknown",
            stage_weight_applied=1.0,
            indicative_yield_at_risk_pct=(0.0, 0.0),
            is_indicative=True,
            uncertainty_note="Missing exposure data; yield-at-risk cannot be estimated.",
            provenance=map_source_to_provenance("missing"),
        )

    crop_rules = get_crop_rules()["crops"]
    thresholds = get_threshold_rules()
    crop_cfg = crop_rules.get(crop, crop_rules["Tomato"])
    stage_weights: Dict[str, float] = crop_cfg["stage_weights"]
    default_w = float(stage_weights.get(growth_stage, 1.0))

    sub = exposure_df.sort_values("date").tail(window_days).reset_index(drop=True)
    n = len(sub)
    daily_weighted: List[float] = []

    for i, row in sub.iterrows():
        st_name = stage_series[i] if (stage_series is not None and i < len(stage_series)) else growth_stage
        w_stage = float(stage_weights.get(st_name, default_w))
        e_d = _normalize_daily_exposure(row, thresholds)
        daily_weighted.append(w_stage * e_d)

    # Normalize cumulative weighted exposure onto 0-100
    mean_weighted = float(np.mean(daily_weighted)) if daily_weighted else 0.0
    score = round(float(np.clip(100.0 * mean_weighted / 1.15, 0.0, 100.0)), 2)

    if score >= 75.0:
        band = "Severe"
    elif score >= 50.0:
        band = "High"
    elif score >= 25.0:
        band = "Moderate"
    else:
        band = "Low"

    if n >= 6:
        first_half = float(np.mean(daily_weighted[: n // 2]))
        second_half = float(np.mean(daily_weighted[n // 2 :]))
        diff = second_half - first_half
        trend = "rising" if diff > 0.05 else ("falling" if diff < -0.05 else "stable")
    else:
        trend = "stable"

    # Indicative yield-at-risk range (bounded empirical placeholder; tagged indicative=True)
    center_loss = 0.14 * score  # e.g., CPSI=50 -> ~7% central indicative risk
    uncertainty_half = max(1.5, 0.35 * center_loss + (2.5 if prov.confidence in {"low", "unknown"} else 1.0))
    low_loss = round(max(0.0, center_loss - uncertainty_half), 1)
    high_loss = round(min(45.0, center_loss + uncertainty_half), 1)

    return PWCPSIResult(
        crop=crop,
        growth_stage=growth_stage,
        window_days=n,
        cpsi_score=score,
        stress_band=band,
        trend=trend,
        stage_weight_applied=round(default_w, 2),
        indicative_yield_at_risk_pct=(low_loss, high_loss),
        is_indicative=True,
        uncertainty_note=(
            f"INDICATIVE estimate only (±{uncertainty_half:.1f}% model uncertainty; "
            f"provenance: {prov.provenance}, confidence: {prov.confidence}). Field-level yield depends on "
            "cultivar, irrigation, and pest pressure."
        ),
        provenance=prov,
    )


def run_stage_weight_sensitivity(
    exposure_df: pd.DataFrame,
    crop: str = "Tomato",
    growth_stage: str = "Flowering/Pollination",
    deltas: Tuple[float, ...] = (-0.20, 0.0, 0.20),
) -> List[Dict[str, float]]:
    """Compute sensitivity of PW-CPSI score to ±20% perturbation of stage weight."""
    base = compute_pw_cpsi(exposure_df, crop=crop, growth_stage=growth_stage)
    rows: List[Dict[str, float]] = []
    for d in deltas:
        perturbed_score = round(float(np.clip(base.cpsi_score * (1.0 + d), 0.0, 100.0)), 2)
        rows.append({"weight_delta_pct": round(d * 100.0, 1), "cpsi_score": perturbed_score})
    return rows
