"""Upcoming Agricultural Disaster Detector & Primary Precaution Engine (EN / MR / HI)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List

import pandas as pd

from src.advisory.action_advisor import AdvisoryPlan
from src.models.plume_forecaster import PlumeForecastResult
from src.models.stomatal_risk_engine import VSURSResult, compute_vpd_kpa


@dataclass(frozen=True)
class DisasterAlert:
    hazard_id: str
    severity: str  # "EMERGENCY" | "WARNING" | "WATCH" | "SAFE"
    title_en: str
    title_mr: str
    title_hi: str
    timing_text: str
    trigger_metric: str
    precautions_en: List[str]
    precautions_mr: List[str]
    precautions_hi: List[str]

    def localized_title(self, lang: str) -> str:
        code = lang.strip().lower()
        if code == "mr":
            return self.title_mr
        if code == "hi":
            return self.title_hi
        return self.title_en

    def localized_precautions(self, lang: str) -> List[str]:
        code = lang.strip().lower()
        if code == "mr":
            return self.precautions_mr
        if code == "hi":
            return self.precautions_hi
        return self.precautions_en

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def detect_upcoming_disasters(
    plume: PlumeForecastResult,
    vsurs: VSURSResult,
    advisory: AdvisoryPlan,
    meteo_df: pd.DataFrame,
    aer_ai: float = 0.4,
) -> List[DisasterAlert]:
    """Scan 48h meteorology, upwind plume forecast, and VSURS for upcoming farm disasters.

    Returns alerts sorted by severity (EMERGENCY -> WARNING -> WATCH -> SAFE).
    """
    alerts: List[DisasterAlert] = []
    df = meteo_df.iloc[:48].copy() if not meteo_df.empty else pd.DataFrame()

    # 1. Toxic / Acidic Plume & Crop Phytotoxicity Hazard
    if plume.intersection_probability >= 0.45 or vsurs.vsurs_score >= 48.0 or advisory.acid_burn_guard_active:
        sev = (
            "EMERGENCY"
            if (plume.intersection_probability >= 0.75 and vsurs.vsurs_score >= 60.0) or vsurs.vsurs_score >= 72.0
            else "WARNING"
        )
        eta = (
            f"Expected in +{plume.arrival_window_hours[0]} to +{plume.arrival_window_hours[1]} hours"
            if plume.arrival_window_hours
            else "Active over the next 6–12 hours"
        )
        alerts.append(
            DisasterAlert(
                hazard_id="TOXIC_PLUME",
                severity=sev,
                title_en=f"Toxic Air / Acidic Plume Approaching ({plume.source_attribution_tag})",
                title_mr=f"विषारी धूर / आम्ल-दाह हवा येत आहे ({plume.source_attribution_tag})",
                title_hi=f"जहरीला धुआं / एसिड झुलसा खतरा आ रहा है ({plume.source_attribution_tag})",
                timing_text=eta,
                trigger_metric=f"Plume Prob: {plume.intersection_probability * 100:.0f}% | VSURS: {vsurs.vsurs_score:.0f}/100",
                precautions_en=[
                    "STOP all overhead sprinklers and foliar sprays immediately (wet leaves cause acid scorch).",
                    "Move irrigation to early morning (05:30–08:30) or evening (17:30–20:00) so stomata stay closed at peak smoke.",
                    "Cover sensitive seedlings/nursery beds if possible, and wash leaves gently ONLY after the plume passes.",
                ],
                precautions_mr=[
                    "तातडीने वरून फवारणी आणि स्प्रिंकलर बंद करा (ओल्या पानांवर आम्ल-दाह होतो).",
                    "दुपारचे पाणी देणे टाळून सकाळी ०५:३०–०८:३० किंवा संध्याकाळी १७:३०–२०:०० वाजता सिंचन करा.",
                    "लहान रोपांवर शक्य असल्यास आच्छादन घाला व धूर पूर्ण गेल्यानंतरच पानांवर हलके पाणी शिंपडा.",
                ],
                precautions_hi=[
                    "तुरंत स्प्रिंकलर व पत्तियों पर छिड़काव बंद करें (गीली पत्तियों पर एसिड झुलसा होता है)।",
                    "दोपहर में सिंचाई न करें; सुबह 05:30–08:30 या शाम 17:30–20:00 बजे सिंचाई करें।",
                    "संवेदनशील नर्सरी पौधों को ढकें और धुआं निकलने के बाद ही पत्तियों की हल्की धुलाई करें।",
                ],
            )
        )

    if not df.empty:
        # 2. Heavy Rain / Storm Squall / High Wind Hazard
        max_wind = float(pd.to_numeric(df["wind_speed_ms"], errors="coerce").max())
        precip_series = pd.to_numeric(df.get("precipitation_mm", pd.Series([0.0] * len(df))), errors="coerce").fillna(0.0)
        max_rain_1h = float(precip_series.max())
        total_rain_24h = float(precip_series.iloc[:24].sum())

        if max_rain_1h >= 5.0 or total_rain_24h >= 20.0 or max_wind >= 8.0:
            sev = "EMERGENCY" if (max_rain_1h >= 12.0 or total_rain_24h >= 45.0 or max_wind >= 12.0) else "WARNING"
            rain_idx = precip_series.idxmax() if max_rain_1h >= 5.0 else pd.to_numeric(df["wind_speed_ms"]).idxmax()
            lead_h = int(list(df.index).index(rain_idx)) + 1
            alerts.append(
                DisasterAlert(
                    hazard_id="STORM_RAIN_SQUALL",
                    severity=sev,
                    title_en="Heavy Rain / Strong Wind Squall Alert",
                    title_mr="मुसळधार पाऊस / जोरदार वाऱ्याचा इशारा",
                    title_hi="भारी बारिश / तेज आंधी-तूफान की चेतावनी",
                    timing_text=f"Peak risk around +{lead_h} hours ahead",
                    trigger_metric=f"Peak Wind: {max_wind:.1f} m/s | 24h Rain: {total_rain_24h:.1f} mm",
                    precautions_en=[
                        "Cancel fertilizer and pesticide spraying to avoid chemical wash-off and drift.",
                        "Clear field drainage channels immediately to prevent waterlogging around roots.",
                        "Tie/stake tall crops (Tomato, Grapes, Sugarcane) and harvest mature produce early.",
                    ],
                    precautions_mr=[
                        "खते व कीटकनाशक फवारणी पुढे ढकला (पावसामुळे औषध वाहून जाईल).",
                        "शेतातील पाणी निचरा होण्याचे मार्ग त्वरित मोकळे करा.",
                        "टोमॅटो, द्राक्ष व ऊस पिकाला आधार द्या व तयार माल लवकर काढून घ्या.",
                    ],
                    precautions_hi=[
                        "कीटनाशक और खाद का छिड़काव तुरंत रोकें ताकि दवा बह न जाए।",
                        "खेतों से जल निकासी की नालियां तुरंत साफ करें।",
                        "टमाटर, अंगूर व गन्ने की फसल को सहारा दें और पकी उपज समय से पहले काट लें।",
                    ],
                )
            )

        # 3. Heatwave & Extreme Dry-Wind Stress (High VPD)
        temps = pd.to_numeric(df["temperature_c"], errors="coerce").fillna(28.0)
        rhs = pd.to_numeric(df["relative_humidity_pct"], errors="coerce").fillna(50.0)
        vpds = [compute_vpd_kpa(float(t), float(r)) for t, r in zip(temps, rhs)]
        max_temp = float(temps.max())
        max_vpd = max(vpds) if vpds else 1.5

        if max_temp >= 36.0 or max_vpd >= 2.8:
            sev = "WARNING" if (max_temp >= 39.0 or max_vpd >= 3.4) else "WATCH"
            alerts.append(
                DisasterAlert(
                    hazard_id="HEAT_DRY_STRESS",
                    severity=sev,
                    title_en="Heatwave & Severe Dry-Air Wilting Risk",
                    title_mr="उष्णतेची लाट व पीक कोमेजण्याचा धोका",
                    title_hi="लू / अत्यधिक गर्मी व फसल मुरझाने का खतरा",
                    timing_text="Afternoon peak (12:00–16:00 IST)",
                    trigger_metric=f"Max Temp: {max_temp:.1f}°C | Peak VPD: {max_vpd:.2f} kPa",
                    precautions_en=[
                        "Provide light evening or early-morning drip irrigation to cool the root zone.",
                        "Spread dry straw/organic mulch around plant bases to lock in soil moisture.",
                        "Avoid transplanting seedlings or applying harsh foliar chemicals during afternoon heat.",
                    ],
                    precautions_mr=[
                        "मुळांना थंडावा मिळण्यासाठी सकाळी किंवा संध्याकाळी हलके ठिबक सिंचन द्या.",
                        "ओलावा टिकवण्यासाठी झाडांच्या बुंध्याशी पालापाचोळ्याचे आच्छादन (मल्चिंग) करा.",
                        "दुपारच्या उन्हात रोपांची पुनर्लागवड किंवा तीव्र रासायनिक फवारणी टाळा.",
                    ],
                    precautions_hi=[
                        "जड़ों को ठंडा रखने के लिए सुबह या शाम हल्की ड्रिप सिंचाई करें।",
                        "नमी बचाने के लिए पौधों के पास पुआल या जैविक मल्च बिछाएं।",
                        "दोपहर की तेज धूप में रोपाई या तेज रासायनिक छिड़काव न करें।",
                    ],
                )
            )

        # 4. Frost / Cold-Stress Night Alert
        min_temp = float(temps.min())
        if min_temp <= 8.5:
            sev = "EMERGENCY" if min_temp <= 4.5 else "WARNING"
            alerts.append(
                DisasterAlert(
                    hazard_id="COLD_FROST_STRESS",
                    severity=sev,
                    title_en="Cold Wave / Night Frost Risk",
                    title_mr="तीव्र थंडी व दव/धुक्याचा धोका",
                    title_hi="शीतलहर / रात में पाला पड़ने का खतरा",
                    timing_text="Late night to dawn (02:00–06:30 IST)",
                    trigger_metric=f"Forecast Min Temp: {min_temp:.1f}°C",
                    precautions_en=[
                        "Give light surface irrigation in the evening to keep soil warmer overnight.",
                        "Cover young vegetable nurseries and fruiting bunches with crop cover or shade cloth.",
                        "Avoid pruning or foliar nitrogen sprays until minimum night temperatures rise.",
                    ],
                    precautions_mr=[
                        "रात्री जमीन गरम राहण्यासाठी संध्याकाळी हलके पाणी द्या.",
                        "रोपवाटिका व कोवळ्या फळांवर क्रॉप कव्हर किंवा साडी/कापडाचे आच्छादन घाला.",
                        "थंडी कमी होईपर्यंत छाटणी व युरियाची फवारणी टाळा.",
                    ],
                    precautions_hi=[
                        "रात में मिट्टी गर्म रखने के लिए शाम को हल्की सिंचाई करें।",
                        "छोटी नर्सरी और फलों को क्रॉप कवर या कपड़े से ढकें।",
                        "तापमान सामान्य होने तक छंटाई और यूरिया छिड़काव टालें।",
                    ],
                )
            )

    # 5. High Smoke / Dust Aerosol Blanket
    if aer_ai >= 1.5 and not any(a.hazard_id == "TOXIC_PLUME" for a in alerts):
        alerts.append(
            DisasterAlert(
                hazard_id="SMOKE_DUST_BLANKET",
                severity="WATCH",
                title_en="Heavy Smoke & Dust Aerosol Alert",
                title_mr="धूर व धुळीच्या थराचा इशारा",
                title_hi="घने धुएं और धूल की परत की चेतावनी",
                timing_text="Observed over parcel today",
                trigger_metric=f"Satellite Aerosol Index: {aer_ai:.2f}",
                precautions_en=[
                    "Dust settles on leaves and blocks sunlight—plan a clean-water foliar rinse once air clears.",
                    "Keep livestock fodder covered and avoid burning crop residue on bunds.",
                ],
                precautions_mr=[
                    "पानांवर धूळ बसून वाढ थांबते—हवा स्वच्छ झाल्यावर पानांवर स्वच्छ पाण्याची फवारणी करा.",
                    "जनावरांचा चारा झाकून ठेवा व शेतातील काडीकचरा जाळणे टाळा.",
                ],
                precautions_hi=[
                    "पत्तियों पर धूल जमने से प्रकाश-संश्लेषण घटता है—हवा साफ होने पर साफ पानी से धुलाई करें।",
                    "पशुओं का चारा ढककर रखें और खेत की मेड़ पर कचरा न जलाएं।",
                ],
            )
        )

    # Fallback: All Clear card so farmers always see clear reassurance & preventive routine
    if not alerts:
        alerts.append(
            DisasterAlert(
                hazard_id="ALL_CLEAR",
                severity="SAFE",
                title_en="No Imminent Agricultural Disaster Detected (Next 48h)",
                title_mr="पुढील ४८ तासांत कोणताही मोठा धोका नाही (सुरक्षित स्थिती)",
                title_hi="अगले 48 घंटों में कोई बड़ा कृषि खतरा नहीं (सुरक्षित स्थिति)",
                timing_text="Next 48 hours clear",
                trigger_metric=f"VSURS: {vsurs.vsurs_score:.0f}/100 | Plume Prob: {plume.intersection_probability * 100:.0f}%",
                precautions_en=[
                    "Continue normal morning/evening irrigation and scheduled crop care.",
                    "Use calm morning hours (low wind, no inversion) if pesticide/nutrient spraying is planned.",
                    "Keep AgriGuard alerts enabled to get automatic warnings if wind shifts.",
                ],
                precautions_mr=[
                    "सकाळ किंवा संध्याकाळच्या नेहमीच्या वेळेनुसार सिंचन व पीक व्यवस्थापन सुरू ठेवा.",
                    "फवारणी करायची असल्यास सकाळच्या शांत वाऱ्याची वेळ निवडा.",
                    "वाऱ्याची दिशा बदलल्यास तात्काळ सूचना मिळण्यासाठी अलर्ट चालू ठेवा.",
                ],
                precautions_hi=[
                    "सुबह या शाम के नियमित समय पर सिंचाई और फसल देखभाल जारी रखें।",
                    "यदि छिड़काव करना हो तो शांत हवा वाले सुबह के समय का उपयोग करें।",
                    "हवा की दिशा बदलने पर तुरंत चेतावनी पाने के लिए अलर्ट चालू रखें।",
                ],
            )
        )

    order = {"EMERGENCY": 0, "WARNING": 1, "WATCH": 2, "SAFE": 3}
    alerts.sort(key=lambda a: order.get(a.severity, 9))
    return alerts


def format_disaster_sms(
    alerts: List[DisasterAlert],
    crop: str,
    parcel_name: str,
    lang: str = "en",
) -> str:
    """Format the highest-priority upcoming disaster alert & its primary precautions for SMS/WhatsApp."""
    top = alerts[0]
    title = top.localized_title(lang)
    precautions = top.localized_precautions(lang)
    bullets = "\n".join(f"{i}. {p}" for i, p in enumerate(precautions[:3], start=1))

    code = lang.strip().lower()
    if code == "mr":
        return (
            f"🚨 [AgriGuard-VS | {top.severity}] {parcel_name}\n"
            f"पीक: {crop} | {title}\n"
            f"वेळ: {top.timing_text}\n"
            f"प्राथमिक खबरदारी:\n{bullets}"
        )
    if code == "hi":
        return (
            f"🚨 [AgriGuard-VS | {top.severity}] {parcel_name}\n"
            f"फसल: {crop} | {title}\n"
            f"समय: {top.timing_text}\n"
            f"प्राथमिक सावधानियां:\n{bullets}"
        )
    return (
        f"[AgriGuard-VS | {top.severity}] {parcel_name}\n"
        f"Crop: {crop} | {title}\n"
        f"When: {top.timing_text}\n"
        f"Primary Precautions:\n{bullets}"
    )
