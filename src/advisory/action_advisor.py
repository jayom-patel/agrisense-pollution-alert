"""Module D: Prescriptive Agronomic Countermeasure & 48h Safe-Window Scheduler."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import pandas as pd

from src.config import CROP_SENSITIVITY_TABLE
from src.models.plume_forecaster import PlumeForecastResult
from src.models.stomatal_risk_engine import VSURSResult


@dataclass(frozen=True)
class SafeSprayWindow:
    start_timestamp_utc: str
    end_timestamp_utc: str
    start_ist_hour: int
    end_ist_hour: int
    duration_hours: int
    avg_wind_ms: float
    avg_pblh_m: float


@dataclass(frozen=True)
class AdvisoryPlan:
    crop: str
    growth_stage: str
    alert_severity: str  # "NORMAL" | "WATCH" | "CRITICAL"
    acid_burn_guard_active: bool
    acid_burn_reason: str
    post_plume_foliar_wash_window: Optional[str]
    irrigation_shift_recommended: bool
    irrigation_advice: str
    safe_spray_windows: List[SafeSprayWindow]
    action_checklist: List[str]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _format_hour_ist(hour: int) -> str:
    h = int(hour) % 24
    return f"{h:02d}:00 IST"


def generate_agronomic_advisory(
    vsurs: VSURSResult,
    plume: PlumeForecastResult,
    meteo_df: pd.DataFrame,
    so2_mol_m2: float = 1.4e-4,
    no2_mol_m2: float = 4.5e-5,
) -> AdvisoryPlan:
    """Translate VSURS, plume ETA, and 48h meteorology into deterministic farming actions."""
    crop_meta = CROP_SENSITIVITY_TABLE.get(vsurs.crop, CROP_SENSITIVITY_TABLE["Tomato"])
    acid_sens = float(crop_meta.get("acid_burn_sensitivity", 1.0))

    # 1. Acid-Burn Prevention Guard
    high_acid_gases = (so2_mol_m2 >= 3.5e-4) or (no2_mol_m2 >= 1.1e-4)
    imminent_plume = plume.intersection_probability >= 0.45
    high_vsurs = vsurs.vsurs_score * acid_sens >= 52.0
    acid_guard = bool(high_acid_gases or imminent_plume or high_vsurs)

    if acid_guard:
        if imminent_plume and plume.arrival_window_hours:
            w_start, w_end = plume.arrival_window_hours
            acid_reason = (
                f"Active/imminent {plume.source_attribution_tag} plume (+{w_start}h to +{w_end}h) "
                f"with elevated SO2/NO2 risk. Wet foliage accelerates acidic leaf scorch in {vsurs.crop}."
            )
            wash_start = w_end + 2
            foliar_wash = (
                f"Schedule gentle post-plume foliar wash +{wash_start}h to +{wash_start + 2}h ahead "
                "(after plume clears and sun is moderate) to remove settled particulates."
            )
        else:
            acid_reason = (
                f"Elevated SO2/NO2 burden (VSURS {vsurs.vsurs_score:.1f}/100). Avoid overhead sprinklers "
                "or foliar nutrient/pesticide sprays until air column clears."
            )
            foliar_wash = "Hold foliar wash for 6–8 hours until SO2/NO2 column density drops below elevated threshold."
    else:
        acid_reason = "Acidic wet-deposition risk is currently low; normal foliar operations permitted in safe wind windows."
        foliar_wash = None

    # 2. Stomatal Closure Irrigation Shift
    midday_open_risk = (vsurs.vsurs_score >= 40.0 and vsurs.stomatal_conductance_gs >= 0.45) or (
        imminent_plume and vsurs.vpd_kpa < 2.2
    )
    if midday_open_risk:
        irrigation_shift = True
        irrigation_advice = (
            "Shift irrigation to early morning (05:30–08:30 IST) or evening (17:30–20:00 IST) to prevent "
            "midday stomatal opening during peak O3/NO2 and plume advection."
        )
    else:
        irrigation_shift = False
        irrigation_advice = "Standard irrigation timing is safe; monitor soil moisture and midday VPD."

    # 3. 48-Hour Safe Spraying Window Scanner
    windows: List[SafeSprayWindow] = []
    if not meteo_df.empty:
        df = meteo_df.iloc[:48].copy().reset_index(drop=True)
        plume_loads = (
            plume.hourly_risk_df["total_plume_load"].to_list()
            if not plume.hourly_risk_df.empty
            else []
        )

        safe_indices: List[int] = []
        for idx, row in df.iterrows():
            wind = float(row.get("wind_speed_ms", 3.0))
            pblh = float(row.get("pblh_m", 600.0))
            precip = float(row.get("precipitation_mm", 0.0))
            ist_h = int(row.get("ist_hour", 11))
            plume_load = float(plume_loads[idx]) if idx < len(plume_loads) else 0.0

            is_daylight_op = 6 <= ist_h <= 18
            is_low_drift = wind <= 3.6
            is_no_inversion = pblh >= 340.0
            is_dry = precip < 0.2
            is_low_plume = plume_load < 0.30

            if is_daylight_op and is_low_drift and is_no_inversion and is_dry and is_low_plume:
                safe_indices.append(idx)

        # Group contiguous hours into spray windows
        if safe_indices:
            groups: List[List[int]] = [[safe_indices[0]]]
            for idx in safe_indices[1:]:
                if idx == groups[-1][-1] + 1:
                    groups[-1].append(idx)
                else:
                    groups.append([idx])

            for grp in groups:
                if len(grp) >= 2:
                    sub = df.iloc[grp]
                    windows.append(
                        SafeSprayWindow(
                            start_timestamp_utc=str(sub.iloc[0].get("timestamp_utc", "")),
                            end_timestamp_utc=str(sub.iloc[-1].get("timestamp_utc", "")),
                            start_ist_hour=int(sub.iloc[0].get("ist_hour", 8)),
                            end_ist_hour=int(sub.iloc[-1].get("ist_hour", 10)),
                            duration_hours=len(grp),
                            avg_wind_ms=round(float(sub["wind_speed_ms"].mean()), 2),
                            avg_pblh_m=round(float(sub["pblh_m"].mean()), 0),
                        )
                    )

    # Severity tier
    if vsurs.vsurs_score >= 70.0 or (plume.intersection_probability >= 0.72 and vsurs.vsurs_score >= 52.0):
        severity = "CRITICAL"
    elif vsurs.vsurs_score >= 45.0 or plume.intersection_probability >= 0.45:
        severity = "WATCH"
    else:
        severity = "NORMAL"

    checklist: List[str] = []
    if acid_guard:
        checklist.append("STOP overhead sprinklers & foliar sprays while plume/acidic gas levels are elevated.")
        if foliar_wash:
            checklist.append(foliar_wash)
    else:
        checklist.append("Foliar operations safe from acid-scorch perspective.")

    if irrigation_shift:
        checklist.append(irrigation_advice)
    if windows:
        w0 = windows[0]
        checklist.append(
            f"Next safe spray window: {_format_hour_ist(w0.start_ist_hour)}–{_format_hour_ist(w0.end_ist_hour)} "
            f"({w0.duration_hours}h, wind {w0.avg_wind_ms} m/s, PBLH {w0.avg_pblh_m:.0f} m)."
        )
    else:
        checklist.append("No calm, inversion-free daytime spray window found in the next 48 hours; defer spraying.")

    return AdvisoryPlan(
        crop=vsurs.crop,
        growth_stage=vsurs.growth_stage,
        alert_severity=severity,
        acid_burn_guard_active=acid_guard,
        acid_burn_reason=acid_reason,
        post_plume_foliar_wash_window=foliar_wash,
        irrigation_shift_recommended=irrigation_shift,
        irrigation_advice=irrigation_advice,
        safe_spray_windows=windows[:4],
        action_checklist=checklist,
    )
