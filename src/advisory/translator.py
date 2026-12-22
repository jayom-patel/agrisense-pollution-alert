"""Concise multilingual advisory templates in English, Marathi (मराठी), and Hindi (हिन्दी)."""

from __future__ import annotations

from typing import Dict

from src.advisory.action_advisor import AdvisoryPlan
from src.models.plume_forecaster import PlumeForecastResult
from src.models.stomatal_risk_engine import VSURSResult


CROP_NAMES_MR: Dict[str, str] = {
    "Sugarcane": "ऊस",
    "Onion": "कांदा",
    "Tomato": "टोमॅटो",
    "Grapes": "द्राक्षे",
    "Pomegranate": "डाळिंब",
    "Leafy Vegetables": "पालेभाज्या",
}

CROP_NAMES_HI: Dict[str, str] = {
    "Sugarcane": "गन्ना",
    "Onion": "प्याज",
    "Tomato": "टमाटर",
    "Grapes": "अंगूर",
    "Pomegranate": "अनार",
    "Leafy Vegetables": "पत्तेदार सब्जियां",
}

SOURCE_NAMES_MR: Dict[str, str] = {
    "Industrial/Urban Drift": "औद्योगिक/शहरी धूर",
    "Biomass/Stubble Burning": "शेतातील काडीकचरा जाळण्याचा धूर",
    "Local Dust/Aerosol": "स्थानिक धूळ व वीटभट्टी धूर",
    "Low / Background Drift": "कमी / सामान्य हवा",
}

SOURCE_NAMES_HI: Dict[str, str] = {
    "Industrial/Urban Drift": "औद्योगिक/शहरी धुआं",
    "Biomass/Stubble Burning": "पराली/कचरा जलाने का धुआं",
    "Local Dust/Aerosol": "स्थानीय धूल व भट्ठा धुआं",
    "Low / Background Drift": "कम / सामान्य हवा",
}


def render_farmer_advisory(
    plan: AdvisoryPlan,
    vsurs: VSURSResult,
    plume: PlumeForecastResult,
    lang: str = "en",
) -> str:
    """Render a short, actionable, jargon-free advisory in EN, Marathi (mr), or Hindi (hi)."""
    code = lang.strip().lower()
    eta_text = (
        f"+{plume.arrival_window_hours[0]}–{plume.arrival_window_hours[1]}h"
        if plume.arrival_window_hours
        else "N/A"
    )
    spray_text = (
        f"{plan.safe_spray_windows[0].start_ist_hour:02d}:00–{plan.safe_spray_windows[0].end_ist_hour:02d}:00 IST"
        if plan.safe_spray_windows
        else "Defer 48h"
    )

    if code == "mr":
        crop_mr = CROP_NAMES_MR.get(plan.crop, plan.crop)
        src_mr = SOURCE_NAMES_MR.get(plume.source_attribution_tag, plume.source_attribution_tag)
        guard_line = (
            "तात्काळ सूचना: वरून फवारणी व स्प्रिंकलर बंद ठेवा (पाने जळण्याचा धोका)."
            if plan.acid_burn_guard_active
            else "फवारणी व स्प्रिंकलरसाठी आम्ल-दाह धोका कमी आहे."
        )
        irr_line = (
            "पाणी देण्याची वेळ सकाळी ०५:३०–०८:३० किंवा संध्याकाळी १७:३०–२०:०० ठेवा."
            if plan.irrigation_shift_recommended
            else "नियमित सिंचन वेळ सुरक्षित आहे."
        )
        wash_line = (
            "धूर गेल्यानंतर पानांवरील धूळ धुण्यासाठी हलकी फवारणी करा."
            if plan.post_plume_foliar_wash_window
            else ""
        )
        return (
            f"[AgriGuard-VS | {plan.alert_severity}] पीक: {crop_mr} | पीक-धोका निर्देशांक (VSURS): {vsurs.vsurs_score:.0f}/100\n"
            f"स्रोत: {src_mr} (येण्याची शक्यता: {eta_text})\n"
            f"{guard_line}\n"
            f"{irr_line}\n"
            f"सुरक्षित फवारणी वेळ: {spray_text}"
            + (f"\n{wash_line}" if wash_line else "")
        )

    if code == "hi":
        crop_hi = CROP_NAMES_HI.get(plan.crop, plan.crop)
        src_hi = SOURCE_NAMES_HI.get(plume.source_attribution_tag, plume.source_attribution_tag)
        guard_line = (
            "जरूरी चेतावनी: धुएं के समय स्प्रिंकलर व पत्ती पर छिड़काव न करें (एसिड झुलसा का खतरा)।"
            if plan.acid_burn_guard_active
            else "पत्ती झुलसने का खतरा कम है।"
        )
        irr_line = (
            "सिंचाई सुबह 05:30–08:30 या शाम 17:30–20:00 बजे करें ताकि दोपहर में प्रदूषण अवशोषण कम हो।"
            if plan.irrigation_shift_recommended
            else "सामान्य सिंचाई समय सुरक्षित है।"
        )
        wash_line = (
            "प्रदूषण निकलने के बाद पत्तियों से धूल हटाने हेतु हल्की धुलाई करें।"
            if plan.post_plume_foliar_wash_window
            else ""
        )
        return (
            f"[AgriGuard-VS | {plan.alert_severity}] फसल: {crop_hi} | फसल-जोखिम (VSURS): {vsurs.vsurs_score:.0f}/100\n"
            f"स्रोत: {src_hi} (अनुमानित समय: {eta_text})\n"
            f"{guard_line}\n"
            f"{irr_line}\n"
            f"सुरक्षित छिड़काव समय: {spray_text}"
            + (f"\n{wash_line}" if wash_line else "")
        )

    # Default English
    guard_line = (
        "ACTION: Pause overhead sprinklers & foliar sprays (acid leaf-scorch guard active)."
        if plan.acid_burn_guard_active
        else "Acid-burn guard inactive; foliar spraying allowed during calm hours."
    )
    irr_line = (
        "Shift irrigation to 05:30–08:30 or 17:30–20:00 IST to reduce daytime stomatal uptake."
        if plan.irrigation_shift_recommended
        else "Regular irrigation schedule is safe."
    )
    return (
        f"[AgriGuard-VS | {plan.alert_severity}] Crop: {plan.crop} ({plan.growth_stage}) | VSURS: {vsurs.vsurs_score:.0f}/100\n"
        f"Upwind Source: {plume.source_attribution_tag} (ETA: {eta_text}, Prob: {plume.intersection_probability * 100:.0f}%)\n"
        f"{guard_line}\n"
        f"{irr_line}\n"
        f"Safe Spray Window: {spray_text}"
    )
