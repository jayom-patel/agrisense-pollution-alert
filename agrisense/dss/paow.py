"""F3: Pollution-Aware Operation Window Optimiser (PAOW) across 5 farm operations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from agrisense.rules_loader import get_crop_rules, get_threshold_rules


OPERATIONS = (
    "pesticide_spray",
    "foliar_fertilizer",
    "leaf_wash",
    "soil_fertilizer",
    "irrigation",
)

RAINFAST_HOURS = {
    "fast_1h": 1,
    "standard_4h": 4,
    "systemic_6h": 6,
}


@dataclass(frozen=True)
class OperationWindow:
    operation: str
    start_timestamp_utc: str
    end_timestamp_utc: str
    start_ist_hour: int
    end_ist_hour: int
    duration_hours: int
    suitability_score: float  # 0-100
    avg_wind_ms: float
    avg_ventilation_index: float
    reason: str


@dataclass(frozen=True)
class PAOWPlanResult:
    crop: str
    growth_stage: str
    rainfast_class: str
    windows_by_operation: Dict[str, List[OperationWindow]]
    flagged_typical_hours_count: int
    total_daytime_hours_checked: int
    avoided_input_waste_inr_per_ha: float
    avoided_water_waste_l_per_ha: float
    assumptions_note: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "crop": self.crop,
            "growth_stage": self.growth_stage,
            "rainfast_class": self.rainfast_class,
            "windows_by_operation": {
                op: [asdict(w) for w in wins] for op, wins in self.windows_by_operation.items()
            },
            "flagged_typical_hours_count": self.flagged_typical_hours_count,
            "total_daytime_hours_checked": self.total_daytime_hours_checked,
            "avoided_input_waste_inr_per_ha": self.avoided_input_waste_inr_per_ha,
            "avoided_water_waste_l_per_ha": self.avoided_water_waste_l_per_ha,
            "assumptions_note": self.assumptions_note,
        }


def optimize_operation_windows(
    meteo_df: pd.DataFrame,
    plume_hourly_df: Optional[pd.DataFrame] = None,
    crop: str = "Tomato",
    growth_stage: str = "Flowering/Pollination",
    rainfast_class: str = "standard_4h",
    aer_ai: float = 0.5,
) -> PAOWPlanResult:
    """Rank safe operation windows and quantify avoidable input/water waste vs weather-only timing."""
    thresholds = get_threshold_rules()["agronomy_operations"]
    crop_cfg = get_crop_rules()["crops"].get(crop, get_crop_rules()["crops"]["Tomato"])

    max_wind = float(thresholds["max_safe_spray_wind_ms"])
    min_pblh = float(thresholds["min_ventilation_pblh_m"])
    min_vi = float(thresholds["min_ventilation_index_m2_s"])
    spray_cost_inr = float(thresholds["estimated_spray_cost_inr_per_ha"])
    wash_water_l = float(thresholds["manual_wash_water_l_per_ha"])
    disease_risk = str(crop_cfg.get("disease_wetting_risk", "medium"))
    rain_horizon = RAINFAST_HOURS.get(rainfast_class, 4)

    if meteo_df.empty:
        return PAOWPlanResult(
            crop=crop,
            growth_stage=growth_stage,
            rainfast_class=rainfast_class,
            windows_by_operation={op: [] for op in OPERATIONS},
            flagged_typical_hours_count=0,
            total_daytime_hours_checked=0,
            avoided_input_waste_inr_per_ha=0.0,
            avoided_water_waste_l_per_ha=0.0,
            assumptions_note="No hourly meteorology available.",
        )

    df = meteo_df.iloc[:48].copy().reset_index(drop=True)
    plume_loads = (
        plume_hourly_df["total_plume_load"].to_list()
        if plume_hourly_df is not None and not plume_hourly_df.empty and "total_plume_load" in plume_hourly_df.columns
        else [0.0] * len(df)
    )
    precip = pd.to_numeric(df.get("precipitation_mm", pd.Series([0.0] * len(df))), errors="coerce").fillna(0.0).to_numpy()
    winds = pd.to_numeric(df["wind_speed_ms"], errors="coerce").fillna(2.5).to_numpy()
    pblhs = pd.to_numeric(df.get("pblh_m", pd.Series([650.0] * len(df))), errors="coerce").fillna(650.0).to_numpy()
    rhs = pd.to_numeric(df["relative_humidity_pct"], errors="coerce").fillna(55.0).to_numpy()
    temps = pd.to_numeric(df["temperature_c"], errors="coerce").fillna(26.0).to_numpy()
    ist_hours = pd.to_numeric(df.get("ist_hour", pd.Series([10] * len(df))), errors="coerce").fillna(10).astype(int).to_numpy()

    windows_by_op: Dict[str, List[OperationWindow]] = {op: [] for op in OPERATIONS}
    flagged_typical = 0
    total_typical = 0

    for op in OPERATIONS:
        good_indices: List[int] = []
        hourly_scores: Dict[int, float] = {}

        for i in range(len(df)):
            wind = float(winds[i])
            pblh = float(pblhs[i])
            vi = wind * pblh
            rh = float(rhs[i])
            temp = float(temps[i])
            ist_h = int(ist_hours[i])
            p_load = float(plume_loads[i]) if i < len(plume_loads) else 0.0
            rain_ahead = float(np.sum(precip[i : min(len(df), i + rain_horizon)]))

            if op == "pesticide_spray":
                ok = (
                    (6 <= ist_h <= 18)
                    and wind <= max_wind
                    and pblh >= min_pblh
                    and vi >= min_vi
                    and rain_ahead < 0.5
                    and p_load < 0.30
                    and temp <= 35.0
                )
                if 11 <= ist_h <= 15:
                    total_typical += 1
                    if not ok:
                        flagged_typical += 1
                score = 100.0 - 12.0 * wind - 40.0 * p_load - 15.0 * min(1.0, rain_ahead)
            elif op == "foliar_fertilizer":
                # Avoid leaf-wetness fungal risk + plume acid scorch + high-temp evaporation
                leaf_wet_risk = rh >= 85.0 and disease_risk == "high"
                ok = (
                    (6 <= ist_h <= 10 or 16 <= ist_h <= 18)
                    and wind <= max_wind
                    and rain_ahead < 0.5
                    and p_load < 0.25
                    and not leaf_wet_risk
                    and temp <= 33.0
                )
                score = 95.0 - 10.0 * wind - 45.0 * p_load - (15.0 if leaf_wet_risk else 0.0)
            elif op == "leaf_wash":
                # Do NOT wash during flowering/fruiting or during active plume or high fungal risk
                stage_blocked = any(k in growth_stage for k in ("Flowering", "Fruiting", "Maturity"))
                ok = (
                    not stage_blocked
                    and (7 <= ist_h <= 11)
                    and p_load < 0.20
                    and rain_ahead < 1.0
                    and (disease_risk != "high" or rh < 78.0)
                )
                score = 90.0 - 30.0 * p_load + 8.0 * min(2.0, aer_ai)
            elif op == "soil_fertilizer":
                ok = (6 <= ist_h <= 18) and float(precip[i]) < 4.0 and wind <= 6.5
                score = 92.0 - 5.0 * wind - 10.0 * float(precip[i])
            else:  # irrigation
                # Prefer early morning / evening to avoid midday stomatal pollutant uptake
                ok = (ist_h <= 8 or ist_h >= 17) and float(precip[i]) < 2.0
                score = 96.0 - (25.0 if 10 <= ist_h <= 15 else 0.0) - 20.0 * p_load

            if ok:
                good_indices.append(i)
                hourly_scores[i] = float(np.clip(score, 10.0, 100.0))

        # Group contiguous hours (>=2h) and rank descending by suitability score
        if good_indices:
            groups: List[List[int]] = [[good_indices[0]]]
            for idx in good_indices[1:]:
                if idx == groups[-1][-1] + 1:
                    groups[-1].append(idx)
                else:
                    groups.append([idx])
            ranked: List[OperationWindow] = []
            for grp in groups:
                if len(grp) >= 2:
                    avg_w = round(float(np.mean(winds[grp])), 2)
                    avg_vi = round(float(np.mean(winds[grp] * pblhs[grp])), 0)
                    avg_sc = round(float(np.mean([hourly_scores[g] for g in grp])), 1)
                    ranked.append(
                        OperationWindow(
                            operation=op,
                            start_timestamp_utc=str(df.iloc[grp[0]].get("timestamp_utc", "")),
                            end_timestamp_utc=str(df.iloc[grp[-1]].get("timestamp_utc", "")),
                            start_ist_hour=int(ist_hours[grp[0]]),
                            end_ist_hour=int(ist_hours[grp[-1]]),
                            duration_hours=len(grp),
                            suitability_score=avg_sc,
                            avg_wind_ms=avg_w,
                            avg_ventilation_index=avg_vi,
                            reason=f"Wind {avg_w} m/s, ventilation {avg_vi:.0f} m²/s, rainfast ({rain_horizon}h) clear.",
                        )
                    )
            ranked.sort(key=lambda w: w.suitability_score, reverse=True)
            windows_by_op[op] = ranked[:3]

    # Quantify avoided waste when PAOW blocks poor daytime spray windows or unneeded wash
    waste_fraction = (flagged_typical / total_typical) if total_typical > 0 else 0.0
    avoided_inr = round(spray_cost_inr * min(1.0, waste_fraction), 0)
    avoided_water = round(wash_water_l if not windows_by_op["leaf_wash"] else wash_water_l * 0.25, 0)

    return PAOWPlanResult(
        crop=crop,
        growth_stage=growth_stage,
        rainfast_class=rainfast_class,
        windows_by_operation=windows_by_op,
        flagged_typical_hours_count=flagged_typical,
        total_daytime_hours_checked=total_typical,
        avoided_input_waste_inr_per_ha=avoided_inr,
        avoided_water_waste_l_per_ha=avoided_water,
        assumptions_note=(
            f"Assumes spray input cost INR {spray_cost_inr:.0f}/ha and manual leaf-wash volume {wash_water_l:.0f} L/ha "
            f"(from rules/thresholds.yaml); {flagged_typical}/{total_typical} typical 11:00–15:00 spray hours flagged."
        ),
    )
