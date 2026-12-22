"""F4: Wash-or-Wait Counterfactual Engine (Rain wash-off vs manual foliar wash)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict

import pandas as pd

from agrisense.rules_loader import get_crop_rules, get_threshold_rules


@dataclass(frozen=True)
class WashOrWaitDecision:
    recommendation: str  # "WAIT_FOR_RAIN" | "MANUAL_WASH" | "SKIP_STAGE_GUARD" | "NOT_NEEDED"
    forecast_rain_24h_mm: float
    rain_washoff_threshold_mm: float
    water_saved_l_per_ha: float
    dust_aerosol_index: float
    explanation: str
    rule_source: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def evaluate_wash_or_wait(
    meteo_df: pd.DataFrame,
    aer_ai: float,
    crop: str = "Tomato",
    growth_stage: str = "Vegetative",
    plume_active: bool = False,
    water_scarce: bool = False,
) -> WashOrWaitDecision:
    """Decide between manual leaf wash and waiting for forecast rain wash-off."""
    thresholds = get_threshold_rules()["agronomy_operations"]
    rain_thresh = float(thresholds["rain_washoff_threshold_mm"])
    manual_water = float(thresholds["manual_wash_water_l_per_ha"])
    rule_src = str(thresholds.get("source", "rules/thresholds.yaml"))

    crop_cfg = get_crop_rules()["crops"].get(crop, get_crop_rules()["crops"]["Tomato"])
    disease_risk = str(crop_cfg.get("disease_wetting_risk", "medium"))

    rain_24h = 0.0
    if not meteo_df.empty and "precipitation_mm" in meteo_df.columns:
        rain_24h = float(pd.to_numeric(meteo_df["precipitation_mm"].iloc[:24], errors="coerce").fillna(0.0).sum())

    stage_blocked = any(k in growth_stage for k in ("Flowering", "Fruiting", "Maturity"))
    needs_cleaning = aer_ai >= 1.1 or plume_active

    if not needs_cleaning:
        return WashOrWaitDecision(
            recommendation="NOT_NEEDED",
            forecast_rain_24h_mm=round(rain_24h, 2),
            rain_washoff_threshold_mm=rain_thresh,
            water_saved_l_per_ha=manual_water,
            dust_aerosol_index=round(aer_ai, 3),
            explanation="Particulate load is low, so no manual leaf wash is needed today (saving water and labour).",
            rule_source=rule_src,
        )

    if stage_blocked:
        return WashOrWaitDecision(
            recommendation="SKIP_STAGE_GUARD",
            forecast_rain_24h_mm=round(rain_24h, 2),
            rain_washoff_threshold_mm=rain_thresh,
            water_saved_l_per_ha=manual_water,
            dust_aerosol_index=round(aer_ai, 3),
            explanation=f"Skip leaf washing during {growth_stage} stage to avoid flower drop, pollination loss, or fruit wetting rot.",
            rule_source=rule_src,
        )

    if rain_24h >= rain_thresh or (water_scarce and rain_24h >= 0.65 * rain_thresh):
        return WashOrWaitDecision(
            recommendation="WAIT_FOR_RAIN",
            forecast_rain_24h_mm=round(rain_24h, 2),
            rain_washoff_threshold_mm=rain_thresh,
            water_saved_l_per_ha=manual_water,
            dust_aerosol_index=round(aer_ai, 3),
            explanation=(
                f"Wait for {rain_24h:.1f} mm of forecast rain over the next 24h to naturally wash leaf dust "
                f"and save {manual_water:.0f} L/ha of water."
            ),
            rule_source=rule_src,
        )

    mist_note = "Use a gentle morning mist only due to foliar disease risk." if disease_risk == "high" else "Rinse gently in early morning after smoke clears."
    return WashOrWaitDecision(
        recommendation="MANUAL_WASH",
        forecast_rain_24h_mm=round(rain_24h, 2),
        rain_washoff_threshold_mm=rain_thresh,
        water_saved_l_per_ha=0.0,
        dust_aerosol_index=round(aer_ai, 3),
        explanation=f"Dry forecast ({rain_24h:.1f} mm < {rain_thresh:.1f} mm wash-off threshold) with heavy dust (AER_AI={aer_ai:.2f}); {mist_note}",
        rule_source=rule_src,
    )
