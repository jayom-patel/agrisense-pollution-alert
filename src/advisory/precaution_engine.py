"""Module G: 3-Stage Agronomic Precaution Playbook (Pre-Arrival, Active Plume, Post-Plume Recovery)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, timedelta
from typing import Dict, List, Optional

import pandas as pd

from src.models.plume_forecaster import PlumeForecastResult


COMPASS_16 = (
    "North", "NNE", "NE", "ENE", "East", "ESE", "SE", "SSE",
    "South", "SSW", "SW", "WSW", "West", "WNW", "NW", "NNW",
)

HIGH_VALUE_CROPS = {"Grapes", "Tomato", "Pomegranate"}


@dataclass(frozen=True)
class ThreeStagePlaybook:
    crop: str
    pollutant_profile: str  # "NO2/SO2" | "Ozone" | "Aerosol/PM" | "Smoke"
    language: str
    acid_burn_lockout_active: bool
    upwind_polyhouse_vent_side: str
    safe_foliar_wash_ready: bool
    scheduled_recovery_check_date: str
    pre_arrival_actions: List[str]
    active_plume_actions: List[str]
    post_plume_actions: List[str]
    mandatory_kvk_disclaimer: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _wind_deg_to_side(wind_from_deg: float) -> str:
    idx = int(((wind_from_deg + 11.25) % 360.0) // 22.5)
    return COMPASS_16[idx]


def infer_primary_pollutant_profile(
    no2_mol_m2: float,
    so2_mol_m2: float,
    o3_mol_m2: float,
    aer_ai: float,
    plume_source_tag: str,
) -> str:
    if "Biomass" in plume_source_tag or "Stubble" in plume_source_tag:
        return "Smoke"
    if so2_mol_m2 >= 3.5e-4 or no2_mol_m2 >= 1.1e-4:
        return "NO2/SO2"
    if o3_mol_m2 >= 0.138:
        return "Ozone"
    if aer_ai >= 1.2:
        return "Aerosol/PM"
    return "NO2/SO2"


def _count_clean_post_plume_hours(
    plume: Optional[PlumeForecastResult],
    load_threshold: float = 0.20,
) -> int:
    if plume is None or plume.hourly_risk_df.empty:
        return 6
    loads = plume.hourly_risk_df["total_plume_load"].to_list()
    # Count longest clean stretch after any peak
    peak_idx = int(max(range(len(loads)), key=lambda i: loads[i])) if loads else 0
    tail = loads[peak_idx + 1 :] if loads[peak_idx] >= load_threshold else loads
    streak = 0
    best = 0
    for val in tail:
        if float(val) < load_threshold:
            streak += 1
            best = max(best, streak)
        else:
            streak = 0
    return best


def build_three_stage_playbook(
    crop: str,
    vsurs_score: float,
    no2_mol_m2: float,
    so2_mol_m2: float,
    o3_mol_m2: float,
    aer_ai: float,
    plume: Optional[PlumeForecastResult] = None,
    meteo_df: Optional[pd.DataFrame] = None,
    pollutant_type: str = "auto",
    lang: str = "en",
    repeated_acid_events: int = 1,
) -> ThreeStagePlaybook:
    """Generate 3-stage crop & pollutant-tailored precautions in English, Marathi, or Hindi."""
    code = lang.strip().lower()
    if code not in {"en", "mr", "hi"}:
        code = "en"

    source_tag = plume.source_attribution_tag if plume else "Low / Background Drift"
    profile = (
        infer_primary_pollutant_profile(no2_mol_m2, so2_mol_m2, o3_mol_m2, aer_ai, source_tag)
        if pollutant_type == "auto"
        else pollutant_type
    )

    wind_deg = 285.0
    if meteo_df is not None and not meteo_df.empty and "wind_dir_deg" in meteo_df.columns:
        wind_deg = float(pd.to_numeric(meteo_df["wind_dir_deg"].iloc[0], errors="coerce") or 285.0)
    vent_side = _wind_deg_to_side(wind_deg)

    acid_lockout = (
        so2_mol_m2 >= 3.5e-4
        or no2_mol_m2 >= 1.1e-4
        or (plume is not None and plume.intersection_probability >= 0.45 and profile in {"NO2/SO2", "Smoke"})
        or vsurs_score >= 55.0
    )
    clean_hours = _count_clean_post_plume_hours(plume)
    wash_ready = clean_hours >= 6
    recovery_date = (date.today() + timedelta(days=7)).isoformat()
    is_high_value = crop in HIGH_VALUE_CROPS

    if code == "mr":
        disclaimer = (
            "महत्त्वाची सूचना: ही सामान्य मार्गदर्शनपर माहिती आहे. कोणताही बायोस्टिम्युलंट किंवा केओलिन वापरण्यापूर्वी "
            "स्थानिक KVK / कृषी अधिकारी व उत्पादनाच्या लेबलवरील मात्रा तपासूनच निर्णय घ्या."
        )
        pre = [
            "दुपारचे ओझोन/NO2 शिखर टाळण्यासाठी सकाळी लवकर (०५:३०–०८:३०) सिंचन पूर्ण करा.",
        ]
        if is_high_value and profile in {"Aerosol/PM", "Ozone", "Smoke"}:
            pre.append(
                "कोरड्या हवामानात उच्च-मूल्य पिकावर (द्राक्षे/टोमॅटो/डाळिंब) धूळ व उष्णतेपासून बचावासाठी कृषी केओलिन (Kaolin) थर किंवा KVK-मान्य अँटिऑक्सिडंट फवारणीचा विचार करा."
            )
        else:
            pre.append("पिकाच्या पानांवरील ओलावा टिकवून ठेवण्यासाठी बुंध्याशी सेंद्रिय आच्छादन करा.")

        active = [
            f"अ‍ॅसिड-दाह व फवारणी बंदी: {'सक्रिय — उच्च NO2/SO2/धूर असताना स्प्रिंकलर व फवारणी पूर्णपणे बंद ठेवा.' if acid_lockout else 'सावधगिरी — धूर वाढल्यास फवारणी टाळा.'}",
            f"पॉलीहाऊस व काढणी सुरक्षा: थेट येणाऱ्या वाऱ्याच्या बाजूचे ({vent_side}) पडदे/व्हेंट्स बंद ठेवा आणि धूळ बसेपर्यंत पालेभाज्या/फळांची काढणी पुढे ढकला.",
            "मानव व पशुधन सुरक्षा: तीव्र धूर/PM2.5 वेळी दुपारी शेतात कष्टाचे काम टाळा व जनावरांचा चारा झाकून ठेवा.",
        ]
        post = [
            "सुरक्षित पान-धुलाई वेळ: प्रदूषण पातळी सलग ६+ तास कमी राहिल्यानंतर रंध्रांवरील धूळ धुण्यासाठी स्वच्छ पाण्याची हलकी फवारणी करा."
            if wash_ready
            else "प्रदूषण कमी होऊन सलग ६ तास हवा स्वच्छ राहिल्यानंतरच पान-धुलाईची वेळ निश्चित केली जाईल.",
            "वारंवार आम्ल-वायूंचा संपर्क झाल्यास हंगामानंतर मातीचा सामू (pH) तपासून घ्या."
            if repeated_acid_events >= 1
            else "पुढील हंगामात मातीचे आरोग्य तपासत रहा.",
            f"७-दिवसांची उपग्रह पीक पुनर्प्राप्ती (Recovery) तपासणी {recovery_date} रोजी स्वयंचलितरीत्या नियोजित केली आहे.",
        ]
    elif code == "hi":
        disclaimer = (
            "महत्वपूर्ण अस्वीकरण: यह केवल सामान्य सलाह है। कृषि केओलिन या KVK-सत्यापित बायोस्टिमुलेंट (एस्कॉर्बिक/सैलिसिलिक एसिड) "
            "का उपयोग करने से पहले स्थानीय कृषि अधिकारी / KVK और लेबल निर्देशों से मात्रा अवश्य सत्यापित करें।"
        )
        pre = [
            "दोपहर के ओजोन/NO2 शिखर से पहले सुबह जल्दी (05:30–08:30) सिंचाई पूरी कर लें।",
        ]
        if is_high_value and profile in {"Aerosol/PM", "Ozone", "Smoke"}:
            pre.append(
                "सूखे मौसम में उच्च-मूल्य फसल (अंगूर/टमाटर/अनार) की सुरक्षा हेतु कृषि केओलिन (Kaolin) फिल्म या KVK-सत्यापित एंटीऑक्सीडेंट (जैसे एस्कॉर्बिक/सैलिसिलिक एसिड) के बारे में KVK से परामर्श लें।"
            )
        else:
            pre.append("खेत की मेड़ और पौधों के पास मल्चिंग से नमी सुरक्षित रखें।")

        active = [
            f"एसिड-झुलसा व छिड़काव रोक: {'सक्रिय — उच्च NO2/SO2/PM के दौरान स्प्रिंकलर व पत्ती छिड़काव बिल्कुल न करें।' if acid_lockout else 'सावधानी — धुआं बढ़ने पर छिड़काव रोक दें।'}",
            f"पॉलीहाउस व कटाई सुरक्षा: हवा की दिशा ({vent_side}) वाले साइड-वेंट बंद करें तथा धूल बैठने तक पत्तेदार सब्जियों/फलों की कटाई टालें।",
            "मानव एवं पशु सुरक्षा: गंभीर NO2/PM2.5/O3 के समय दोपहर में बाहरी खेत कार्य सीमित रखें और चारा ढकें।",
        ]
        post = [
            "सुरक्षित पत्ती धुलाई समय: प्रदूषण लगातार 6+ घंटे कम रहने पर स्टोमाटा से धूल हटाने के लिए साफ पानी से हल्की धुलाई करें।"
            if wash_ready
            else "हवा लगातार 6 घंटे साफ रहने के बाद पत्ती धुलाई विंडो सक्रिय होगी।",
            "बार-बार एसिड-गैस संपर्क के बाद मिट्टी का pH परीक्षण अवश्य कराएं।",
            f"7-दिवसीय सैटेलाइट फसल रिकवरी जांच {recovery_date} के लिए निर्धारित की गई है।",
        ]
    else:
        disclaimer = (
            "Safety Disclaimer: General good-practice guidance only. Always verify local KVK / agriculture officer "
            "advice and official product label dosage before applying Kaolin or any antioxidant biostimulant."
        )
        pre = [
            "Shift irrigation to early morning (05:30–08:30 IST) ahead of afternoon ozone/NO2 peaks.",
        ]
        if is_high_value:
            pre.append(
                f"Optional protective priming for {crop}: consult local KVK on dry-condition agricultural Kaolin clay film "
                "(heat/particulate shield) or KVK-verified antioxidant biostimulants (e.g., ascorbic/salicylic acid)."
            )
        else:
            pre.append(f"Prepare {crop} canopy with early-morning soil moisture and organic mulch around root zones.")

        active = [
            f"Acid-Burn & Spray Lockout: {'ACTIVE — DO NOT run overhead sprinklers or foliar/pesticide sprays during elevated NO2/SO2/PM.' if acid_lockout else 'STANDBY — Avoid foliar sprays if upwind smoke thickens.'}",
            f"Polyhouse & Harvest Guard: Close upwind {vent_side} side-vents (wind from {wind_deg:.0f} deg) and delay harvesting leafy/fruit crops until particulate settling clears.",
            "Human & Livestock Safety: Limit strenuous outdoor field work during severe NO2/PM2.5/O3 hours and cover livestock fodder.",
        ]
        post = [
            f"Safe Foliar Wash Window READY ({clean_hours}h clean forecast): Rinse settled stomatal dust gently with clean water."
            if wash_ready
            else f"Hold Foliar Wash: Need 6+ continuous clean hours below threshold (currently {clean_hours}h clean).",
            "Schedule periodic soil pH testing after repeated acid-gas plume events.",
            f"Auto-scheduled 7-day satellite recovery check for {recovery_date}.",
        ]

    return ThreeStagePlaybook(
        crop=crop,
        pollutant_profile=profile,
        language=code,
        acid_burn_lockout_active=acid_lockout,
        upwind_polyhouse_vent_side=vent_side,
        safe_foliar_wash_ready=wash_ready,
        scheduled_recovery_check_date=recovery_date,
        pre_arrival_actions=pre,
        active_plume_actions=active,
        post_plume_actions=post,
        mandatory_kvk_disclaimer=disclaimer,
    )
