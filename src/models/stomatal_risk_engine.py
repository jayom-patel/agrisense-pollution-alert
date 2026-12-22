"""Module B: Crop-Specific Virtual Stomatal Flux & Phytotoxicity Index (VSURS)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict

import numpy as np
import pandas as pd

from src.config import CROP_SENSITIVITY_TABLE, POLLUTANT_BASELINES


@dataclass(frozen=True)
class VSURSResult:
    crop: str
    growth_stage: str
    vpd_kpa: float
    stomatal_conductance_gs: float
    stage_weight: float
    ambient_pollution_index: float
    vsurs_score: float
    risk_tier: str
    pollutant_contributions: Dict[str, float]
    interpretation: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def compute_vpd_kpa(temp_c: float, relative_humidity_pct: float) -> float:
    """Compute Vapor Pressure Deficit (kPa) via the Tetens saturation vapor pressure formula."""
    rh = float(np.clip(relative_humidity_pct, 0.0, 100.0))
    e_s = 0.6108 * math.exp((17.27 * float(temp_c)) / (float(temp_c) + 237.3))
    vpd = max(0.0, e_s * (1.0 - rh / 100.0))
    return round(vpd, 4)


def compute_stomatal_conductance_proxy(
    temp_c: float,
    relative_humidity_pct: float,
    ist_hour: int = 11,
    crop: str = "Tomato",
) -> tuple[float, float]:
    """Estimate dimensionless stomatal conductance g_s in [0, 1] and VPD (kPa).

    Combines diurnal photosynthetic opening (IST hour), temperature suitability, and VPD stomatal closure.
    """
    params = CROP_SENSITIVITY_TABLE.get(crop, CROP_SENSITIVITY_TABLE["Tomato"])
    vpd_kpa = compute_vpd_kpa(temp_c, relative_humidity_pct)

    # Diurnal light/stomatal opening factor: stomata peak mid-morning to early afternoon (06:00-18:00 IST)
    hour_norm = float(ist_hour % 24)
    if 6.0 <= hour_norm <= 18.0:
        f_light = 0.08 + 0.92 * math.sin(math.pi * (hour_norm - 6.0) / 12.0)
    else:
        f_light = 0.08  # minimal nocturnal residual cuticular/stomatal conductance

    # Temperature response factor
    t_opt = float(params["t_opt_c"])
    t_min = float(params["t_min_c"])
    t_max = float(params["t_max_c"])
    if temp_c <= t_min or temp_c >= t_max:
        f_temp = 0.05
    elif temp_c <= t_opt:
        f_temp = 0.15 + 0.85 * ((temp_c - t_min) / max(1.0, t_opt - t_min))
    else:
        f_temp = 0.15 + 0.85 * ((t_max - temp_c) / max(1.0, t_max - t_opt))

    # VPD stomatal closure: high atmospheric dryness causes plants to close stomata to conserve water
    vpd_opt = float(params["vpd_opt_kpa"])
    vpd_crit = float(params["vpd_crit_kpa"])
    if vpd_kpa <= vpd_opt:
        f_vpd = 1.0
    else:
        excess = (vpd_kpa - vpd_opt) / max(0.3, vpd_crit - vpd_opt)
        f_vpd = 1.0 / (1.0 + excess ** 2)

    g_s = float(np.clip(f_light * f_temp * f_vpd, 0.0, 1.0))
    return round(g_s, 4), vpd_kpa


def _normalize_pollutant(value: float, key: str) -> float:
    bounds = POLLUTANT_BASELINES[key]
    bg = bounds["background"]
    sev = bounds["severe"]
    return float(np.clip((float(value) - bg) / max(1e-9, sev - bg), 0.0, 1.4))


def _risk_tier(vsurs_score: float) -> str:
    if vsurs_score >= 75.0:
        return "Severe"
    if vsurs_score >= 50.0:
        return "High"
    if vsurs_score >= 25.0:
        return "Moderate"
    return "Low"


def compute_vsurs(
    no2_mol_m2: float,
    so2_mol_m2: float,
    o3_mol_m2: float,
    aer_ai: float,
    temp_c: float,
    relative_humidity_pct: float,
    ist_hour: int = 11,
    crop: str = "Tomato",
    growth_stage: str = "Flowering/Pollination",
) -> VSURSResult:
    """Compute Virtual Stomatal Uptake & Risk Score (VSURS, 0-100) from S5P columns + meteorology."""
    params = CROP_SENSITIVITY_TABLE.get(crop, CROP_SENSITIVITY_TABLE["Tomato"])
    stage_weights: Dict[str, float] = params["stage_weights"]  # type: ignore[assignment]
    stage_weight = float(stage_weights.get(growth_stage, 1.0))
    p_weights: Dict[str, float] = params["pollutant_weights"]  # type: ignore[assignment]

    g_s, vpd_kpa = compute_stomatal_conductance_proxy(temp_c, relative_humidity_pct, ist_hour, crop)

    norm_no2 = _normalize_pollutant(no2_mol_m2, "no2_mol_m2")
    norm_so2 = _normalize_pollutant(so2_mol_m2, "so2_mol_m2")
    norm_o3 = _normalize_pollutant(o3_mol_m2, "o3_mol_m2")
    norm_aer = _normalize_pollutant(aer_ai, "aer_ai")

    contribs = {
        "NO2": round(p_weights["no2"] * norm_no2, 4),
        "SO2": round(p_weights["so2"] * norm_so2, 4),
        "O3": round(p_weights["o3"] * norm_o3, 4),
        "Aerosol_AI": round(p_weights["aer_ai"] * norm_aer, 4),
    }

    ambient_index = float(sum(contribs.values()))
    # Stomatal uptake weights gaseous phytotoxicity heavily via g_s, while retaining 20% surface deposition term
    uptake_multiplier = 0.20 + 0.80 * g_s
    raw_score = 100.0 * ambient_index * uptake_multiplier * stage_weight
    vsurs_score = round(float(np.clip(raw_score, 0.0, 100.0)), 2)
    tier = _risk_tier(vsurs_score)

    if g_s >= 0.65 and vsurs_score >= 50.0:
        interp = (
            f"Stomata are actively open (g_s={g_s:.2f}, VPD={vpd_kpa:.2f} kPa) during {crop} "
            f"{growth_stage} stage, driving elevated biological pollutant uptake (VSURS {vsurs_score:.1f}/100)."
        )
    elif g_s < 0.30 and ambient_index > 0.45:
        interp = (
            f"Ambient air pollution is elevated, but partial stomatal closure (g_s={g_s:.2f}, "
            f"VPD={vpd_kpa:.2f} kPa) limits acute internal uptake (VSURS {vsurs_score:.1f}/100)."
        )
    else:
        interp = (
            f"{crop} ({growth_stage}) biological uptake risk is {tier.lower()} "
            f"(VSURS {vsurs_score:.1f}/100, g_s={g_s:.2f}, VPD={vpd_kpa:.2f} kPa)."
        )

    return VSURSResult(
        crop=crop,
        growth_stage=growth_stage,
        vpd_kpa=vpd_kpa,
        stomatal_conductance_gs=g_s,
        stage_weight=stage_weight,
        ambient_pollution_index=round(ambient_index, 4),
        vsurs_score=vsurs_score,
        risk_tier=tier,
        pollutant_contributions=contribs,
        interpretation=interp,
    )


def score_daily_vsurs_series(
    s5p_df: pd.DataFrame,
    crop: str = "Tomato",
    growth_stage: str = "Flowering/Pollination",
    midday_temp_c: float = 29.0,
    midday_rh_pct: float = 48.0,
    ist_hour: int = 11,
) -> pd.DataFrame:
    """Apply VSURS scoring across a daily Sentinel-5P DataFrame."""
    if s5p_df.empty:
        return pd.DataFrame(columns=["date", "vsurs_score", "g_s", "vpd_kpa", "risk_tier"])

    rows = []
    for _, row in s5p_df.iterrows():
        res = compute_vsurs(
            no2_mol_m2=float(row.get("no2_mol_m2", 3.0e-5)),
            so2_mol_m2=float(row.get("so2_mol_m2", 1.2e-4)),
            o3_mol_m2=float(row.get("o3_mol_m2", 0.12)),
            aer_ai=float(row.get("aer_ai", 0.3)),
            temp_c=float(row.get("temperature_c", midday_temp_c)),
            relative_humidity_pct=float(row.get("relative_humidity_pct", midday_rh_pct)),
            ist_hour=ist_hour,
            crop=crop,
            growth_stage=growth_stage,
        )
        rows.append(
            {
                "date": row["date"],
                "vsurs_score": res.vsurs_score,
                "g_s": res.stomatal_conductance_gs,
                "vpd_kpa": res.vpd_kpa,
                "ambient_index": res.ambient_pollution_index,
                "risk_tier": res.risk_tier,
            }
        )
    return pd.DataFrame(rows)


def score_hourly_vsurs_profile(
    meteo_df: pd.DataFrame,
    no2_mol_m2: float,
    so2_mol_m2: float,
    o3_mol_m2: float,
    aer_ai: float,
    crop: str = "Tomato",
    growth_stage: str = "Flowering/Pollination",
) -> pd.DataFrame:
    """Compute hourly diurnal VSURS & g_s curve across a meteorology forecast DataFrame."""
    rows = []
    for _, row in meteo_df.iterrows():
        res = compute_vsurs(
            no2_mol_m2=no2_mol_m2,
            so2_mol_m2=so2_mol_m2,
            o3_mol_m2=o3_mol_m2,
            aer_ai=aer_ai,
            temp_c=float(row["temperature_c"]),
            relative_humidity_pct=float(row["relative_humidity_pct"]),
            ist_hour=int(row.get("ist_hour", 11)),
            crop=crop,
            growth_stage=growth_stage,
        )
        rows.append(
            {
                "timestamp_utc": row.get("timestamp_utc", ""),
                "ist_hour": int(row.get("ist_hour", 11)),
                "temperature_c": float(row["temperature_c"]),
                "relative_humidity_pct": float(row["relative_humidity_pct"]),
                "vpd_kpa": res.vpd_kpa,
                "g_s": res.stomatal_conductance_gs,
                "vsurs_score": res.vsurs_score,
                "risk_tier": res.risk_tier,
            }
        )
    return pd.DataFrame(rows)
