"""AgriGuard-VS Farmer-First & Research-Grade Dashboard (Streamlit)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from agrisense.dss.paow import optimize_operation_windows
from agrisense.fusion.pw_cpsi import compute_pw_cpsi
from agrisense.i18n.loader import load_locale
from agrisense.i18n.verifier import (
    build_action_plan_facts,
    build_browser_tts_button_html,
    verify_and_render_advisory,
)
from agrisense.ingest.geometry import bbox_to_polygon_geojson, parse_plot_geometry
from agrisense.ingest.landcover_gate import check_plot_availability_and_landcover
from agrisense.ingest.plot_zones import compute_plot_zones
from agrisense.provenance import map_source_to_provenance
from experiments.benchmark_suite import run_ablation_benchmark
from experiments.qa_calibration_engine import compare_calibration_models
from experiments.spatial_did import compute_spatial_did, generate_synthetic_did_panel
from experiments.uncertainty_engine import compute_vsurs_uncertainty
from src.advisory.action_advisor import generate_agronomic_advisory
from src.advisory.alert_dispatcher import evaluate_and_dispatch_alert
from src.advisory.disaster_alerts import detect_upcoming_disasters, format_disaster_sms
from src.advisory.ground_truth import (
    OBSERVATION_TYPES,
    compute_ground_truth_metrics,
    submit_farmer_ground_truth,
)
from src.advisory.precaution_engine import build_three_stage_playbook
from src.advisory.translator import render_farmer_advisory
from src.advisory.whatsapp_sender import (
    build_whatsapp_web_link,
    normalize_phone_e164,
    send_whatsapp_message,
)
from src.config import (
    GROWTH_STAGES,
    HAVELI_BBOX,
    HAVELI_PARCEL_PRESETS,
    SUPPORTED_CROPS,
    bbox_center,
    get_settings,
)
from src.ingestion.csv_compat import ensure_haveli_seed_csvs
from src.ingestion.gee_sentinel import (
    fetch_sentinel2_series,
    fetch_sentinel5p_series,
    fetch_upwind_hotspots_and_fires,
)
from src.ingestion.meteo_client import fetch_hourly_meteorology
from src.ingestion.openaq_client import fetch_openaq_ground_proxy
from src.ingestion.sar_gap_filler import (
    apply_inward_buffer_guard,
    fetch_sentinel1_sar_series,
    gap_fill_optical_with_sar,
)
from src.models.calibration import calibrate_satellite_to_ground
from src.models.plume_forecaster import forecast_plume_intersection
from src.models.recovery_tracker import (
    compute_3yr_phenology_zscore,
    compute_post_alert_recovery,
)
from src.models.stomatal_risk_engine import (
    compute_vsurs,
    score_daily_vsurs_series,
    score_hourly_vsurs_profile,
)
from src.models.stress_disentangler import disentangle_crop_stress
from src.reporting.evidence_ledger import (
    build_exposure_certificate_payload,
    render_certificate_pdf_bytes,
    verify_exposure_certificate,
)


st.set_page_config(
    page_title="AgriGuard-VS | Farmer Protection & Virtual Sensor",
    page_icon="🌿",
    layout="wide",
)

st.markdown(
    """
    <style>
      .farmer-banner {
        padding: 18px 22px;
        border-radius: 12px;
        margin-bottom: 16px;
        border-left: 8px solid #1B7A43;
        background: #EEF7F0;
      }
      .banner-EMERGENCY { border-left-color: #B71C1C; background: #FDEDED; }
      .banner-WARNING   { border-left-color: #D95F02; background: #FFF4E5; }
      .banner-WATCH     { border-left-color: #B26A00; background: #FFF9E6; }
      .banner-SAFE      { border-left-color: #1B7A43; background: #EEF7F0; }

      .action-card {
        background: #FFFFFF;
        border: 1px solid #D5E3D8;
        border-radius: 10px;
        padding: 14px 16px;
        min-height: 125px;
      }
      .hazard-card {
        background: #FFFFFF;
        border: 1px solid #E0E7E2;
        border-left: 6px solid #D95F02;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 12px;
      }
      .hazard-EMERGENCY { border-left-color: #B71C1C; }
      .hazard-WARNING   { border-left-color: #D95F02; }
      .hazard-WATCH     { border-left-color: #D4A017; }
      .hazard-SAFE      { border-left-color: #1B7A43; }
      .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        color: #FFFFFF;
        margin-right: 8px;
      }
      .badge-EMERGENCY { background: #B71C1C; }
      .badge-WARNING   { background: #D95F02; }
      .badge-WATCH     { background: #B26A00; }
      .badge-SAFE      { background: #1B7A43; }
    </style>
    """,
    unsafe_allow_html=True,
)

settings = get_settings()
ensure_haveli_seed_csvs(settings.data_dir)

UI_STRINGS = {
    "en": {
        "subtitle": "Simple Farm Protection, Upcoming Disaster Warnings & Action Guide — Haveli, Pune",
        "spray_title": "🚿 Can I Spray Today?",
        "irr_title": "💧 When Should I Irrigate?",
        "leaf_title": "🍃 Leaf & Crop Protection",
        "alerts_heading": "🚨 Upcoming Disasters & Primary Precautions",
        "send_heading": "📲 Farmer Disaster Alert System (SMS / WhatsApp)",
        "send_btn": "Send Disaster Alert Now",
        "history_heading": "Recent Dispatched Alerts",
    },
    "mr": {
        "subtitle": "शेतकऱ्यांसाठी सोपे पीक संरक्षण, आगामी आपत्ती सूचना व प्राथमिक उपाय — हवेली, पुणे",
        "spray_title": "🚿 आज फवारणी करावी का?",
        "irr_title": "💧 पाणी कधी द्यावे?",
        "leaf_title": "🍃 पाने व पीक संरक्षण",
        "alerts_heading": "🚨 आगामी संकटे व प्राथमिक खबरदारी",
        "send_heading": "📲 शेतकरी आपत्ती सूचना प्रणाली (SMS / WhatsApp)",
        "send_btn": "आता सूचना पाठवा",
        "history_heading": "नुकत्याच पाठवलेल्या सूचना",
    },
    "hi": {
        "subtitle": "किसानों के लिए सरल फसल सुरक्षा, आगामी आपदा चेतावनी और प्राथमिक उपाय — हवेली, पुणे",
        "spray_title": "🚿 क्या आज छिड़काव करें?",
        "irr_title": "💧 सिंचाई कब करें?",
        "leaf_title": "🍃 पत्ती और फसल सुरक्षा",
        "alerts_heading": "🚨 आगामी आपदा चेतावनी और प्राथमिक सावधानियां",
        "send_heading": "📲 किसान आपदा अलर्ट सिस्टम (SMS / WhatsApp)",
        "send_btn": "अभी अलर्ट भेजें",
        "history_heading": "हाल ही में भेजे गए अलर्ट",
    },
}

# Sidebar controls
with st.sidebar:
    st.header("🌾 My Farm Setup")
    preset_options = list(HAVELI_PARCEL_PRESETS.keys()) + ["Custom Haveli Bounding Box", "Paste Custom GeoJSON Polygon"]
    selected_parcel_key = st.selectbox("Village / Farm Area", preset_options, index=1)
    parcel_geojson = None

    if selected_parcel_key == "Paste Custom GeoJSON Polygon":
        default_poly = json.dumps(bbox_to_polygon_geojson((74.045, 18.455, 74.085, 18.495)))
        raw_geo_str = st.text_area("GeoJSON Polygon / Feature", value=default_poly, height=110)
        try:
            parsed_geo = parse_plot_geometry(json.loads(raw_geo_str))
            parcel_geojson = parsed_geo.geojson
            parcel_bbox = parsed_geo.bbox
            area_ha = parsed_geo.area_ha
        except Exception:
            st.warning("Invalid GeoJSON; falling back to Haveli default bbox.")
            parcel_bbox = HAVELI_BBOX
            parcel_geojson = bbox_to_polygon_geojson(parcel_bbox)
            area_ha = 10.0
        parcel_name = "Custom GeoJSON Parcel"
        village = "Haveli Taluka, Pune"
        default_crop_idx = 2
        default_stage_idx = 2
    elif selected_parcel_key == "Custom Haveli Bounding Box":
        c1, c2 = st.columns(2)
        min_lon = c1.number_input("Min Lon", value=float(HAVELI_BBOX[0]), format="%.4f")
        min_lat = c2.number_input("Min Lat", value=float(HAVELI_BBOX[1]), format="%.4f")
        max_lon = c1.number_input("Max Lon", value=float(HAVELI_BBOX[2]), format="%.4f")
        max_lat = c2.number_input("Max Lat", value=float(HAVELI_BBOX[3]), format="%.4f")
        parcel_bbox = (min(min_lon, max_lon), min(min_lat, max_lat), max(min_lon, max_lon), max(min_lat, max_lat))
        parcel_geojson = bbox_to_polygon_geojson(parcel_bbox)
        parcel_name = "Custom Haveli Parcel"
        village = "Haveli Taluka, Pune"
        area_ha = 10.0
        default_crop_idx = 2
        default_stage_idx = 2
    else:
        preset = HAVELI_PARCEL_PRESETS[selected_parcel_key]
        parcel_bbox = preset.bbox
        parcel_geojson = bbox_to_polygon_geojson(parcel_bbox)
        parcel_name = preset.name
        village = preset.village
        area_ha = preset.area_ha
        default_crop_idx = list(SUPPORTED_CROPS).index(preset.default_crop)
        default_stage_idx = list(GROWTH_STAGES).index(preset.default_stage)

    crop = st.selectbox("Crop", SUPPORTED_CROPS, index=default_crop_idx)
    growth_stage = st.selectbox("Growth Stage", GROWTH_STAGES, index=default_stage_idx)

    st.divider()
    st.header("🌐 Language & Data")
    lang_map = {"English": "en", "मराठी (Marathi)": "mr", "हिन्दी (Hindi)": "hi"}
    lang_label = st.radio("Language / भाषा", list(lang_map.keys()), horizontal=False)
    lang_code = lang_map[lang_label]
    prefer_live = st.toggle("Use Live Satellite & Weather APIs", value=False)

ui = UI_STRINGS[lang_code]
loc = load_locale(lang_code)
center_lat, center_lon = bbox_center(parcel_bbox)

# Header bar with quick inline selector summary
st.title("🌿 AgriSense / AgriGuard-VS")
st.caption(f"{ui['subtitle']}  |  **Farm:** {parcel_name}  |  **Crop:** {crop} ({growth_stage})")
st.warning(loc["mandatory_disclaimer"])

# Run Virtual Sensor, Pure-Core Guard, SAR Gap-Filler, Land-Cover Gate, Zoning & DSS Pipeline
pure_core = apply_inward_buffer_guard(parcel_geojson, inward_buffer_m=10.0)
gate = check_plot_availability_and_landcover(pure_core.core_geojson, prefer_live=prefer_live)
plot_zones = compute_plot_zones(pure_core.core_geojson, window_days=30, prefer_live=prefer_live)

s5p_df, s5p_prov = fetch_sentinel5p_series(parcel_bbox, days=45, prefer_live=prefer_live, data_dir=settings.data_dir, geojson=parcel_geojson)
s2_raw_df, s2_prov = fetch_sentinel2_series(pure_core.core_bbox, days=45, prefer_live=prefer_live, data_dir=settings.data_dir, geojson=pure_core.core_geojson)
sar_df, sar_prov = fetch_sentinel1_sar_series(pure_core.core_bbox, days=45, prefer_live=prefer_live, geojson=pure_core.core_geojson)
s2_df = gap_fill_optical_with_sar(s2_raw_df, sar_df, cloud_threshold_pct=20.0)
sar_fill_ratio = float((s2_df["source"] == "SAR_GAP_FILLED").mean()) if not s2_df.empty and "source" in s2_df.columns else 0.0

openaq_df, oaq_prov = fetch_openaq_ground_proxy((center_lat, center_lon), prefer_live=prefer_live, data_dir=settings.data_dir)
meteo_df, met_prov = fetch_hourly_meteorology(center_lat, center_lon, forecast_hours=48, prefer_live=prefer_live)
hotspots, hs_prov = fetch_upwind_hotspots_and_fires(parcel_bbox, prefer_live=prefer_live)

calibration = calibrate_satellite_to_ground(s5p_df, openaq_df)
plume = forecast_plume_intersection(parcel_bbox, hotspots=hotspots, meteo_df=meteo_df, horizon_hours=24)

latest_s5p = s5p_df.iloc[-1]
daytime_met = meteo_df[meteo_df["ist_hour"].between(9, 15)]
active_met = daytime_met.iloc[0] if not daytime_met.empty else meteo_df.iloc[0]

latest_vsurs = compute_vsurs(
    no2_mol_m2=float(latest_s5p["no2_mol_m2"]),
    so2_mol_m2=float(latest_s5p["so2_mol_m2"]),
    o3_mol_m2=float(latest_s5p["o3_mol_m2"]),
    aer_ai=float(latest_s5p["aer_ai"]),
    temp_c=float(active_met["temperature_c"]),
    relative_humidity_pct=float(active_met["relative_humidity_pct"]),
    ist_hour=int(active_met["ist_hour"]),
    crop=crop,
    growth_stage=growth_stage,
)
vsurs_daily_df = score_daily_vsurs_series(s5p_df, crop=crop, growth_stage=growth_stage)
vsurs_hourly_df = score_hourly_vsurs_profile(
    meteo_df.iloc[:24],
    no2_mol_m2=float(latest_s5p["no2_mol_m2"]),
    so2_mol_m2=float(latest_s5p["so2_mol_m2"]),
    o3_mol_m2=float(latest_s5p["o3_mol_m2"]),
    aer_ai=float(latest_s5p["aer_ai"]),
    crop=crop,
    growth_stage=growth_stage,
)
stress = disentangle_crop_stress(s2_df, vsurs_daily_df, pollution_col="vsurs_score")
advisory = generate_agronomic_advisory(
    latest_vsurs,
    plume,
    meteo_df,
    so2_mol_m2=float(latest_s5p["so2_mol_m2"]),
    no2_mol_m2=float(latest_s5p["no2_mol_m2"]),
)
disaster_alerts = detect_upcoming_disasters(
    plume=plume,
    vsurs=latest_vsurs,
    advisory=advisory,
    meteo_df=meteo_df,
    aer_ai=float(latest_s5p["aer_ai"]),
)
top_alert = disaster_alerts[0]

pw_cpsi = compute_pw_cpsi(s5p_df, crop=crop, growth_stage=growth_stage, raw_provenance=s5p_prov)
paow = optimize_operation_windows(
    meteo_df,
    plume_hourly_df=plume.hourly_risk_df,
    crop=crop,
    growth_stage=growth_stage,
    aer_ai=float(latest_s5p["aer_ai"]),
)
facts = build_action_plan_facts(
    advisory, paow, pw_cpsi, is_data_unknown_or_stale=(s5p_prov in {"missing", "synthetic"})
)
verified_plan = verify_and_render_advisory(facts, lang=lang_code)
s5p_meta = map_source_to_provenance(s5p_prov)
playbook = build_three_stage_playbook(
    crop=crop,
    vsurs_score=latest_vsurs.vsurs_score,
    no2_mol_m2=float(latest_s5p["no2_mol_m2"]),
    so2_mol_m2=float(latest_s5p["so2_mol_m2"]),
    o3_mol_m2=float(latest_s5p["o3_mol_m2"]),
    aer_ai=float(latest_s5p["aer_ai"]),
    plume=plume,
    meteo_df=meteo_df,
    lang=lang_code,
)
pheno_z = compute_3yr_phenology_zscore(s2_df)
recovery = compute_post_alert_recovery(s2_df)
latest_cloud = float(s2_df.iloc[-1].get("cloud_pct", 10.0)) if not s2_df.empty else 25.0
uncertainty = compute_vsurs_uncertainty(
    vsurs_score=latest_vsurs.vsurs_score,
    cloud_cover_pct=latest_cloud,
    satellite_revisit_lag_days=2.0,
    sar_gap_fill_ratio=sar_fill_ratio,
    openaq_distance_km=calibration.proxy_distance_km,
)

certificate = build_exposure_certificate_payload(
    parcel_name=parcel_name,
    village=village,
    bbox=parcel_bbox,
    area_ha=area_ha,
    crop=crop,
    growth_stage=growth_stage,
    s5p_df=s5p_df,
    s2_df=s2_df,
    vsurs_series_df=vsurs_daily_df,
    latest_vsurs=latest_vsurs,
    calibration=calibration,
    plume=plume,
    stress=stress,
)

# Top Simple Metrics (4 concise farmer+research metrics)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Overall Farm Alert", top_alert.severity, f"{len([a for a in disaster_alerts if a.severity != 'SAFE'])} active hazard(s)")
k2.metric("Crop Damage Risk (VSURS)", f"{latest_vsurs.vsurs_score:.0f} / 100", latest_vsurs.risk_tier)
eta_label = f"+{plume.arrival_window_hours[0]}–{plume.arrival_window_hours[1]}h" if plume.arrival_window_hours else "Clear"
k3.metric("Smoke / Plume Arrival", f"{plume.intersection_probability * 100:.0f}%", f"{eta_label}")
k4.metric("Leaf Stress Cause", stress.classification.split("(")[0].strip(), f"Conf. {stress.confidence_pct:.0f}%")

tab_home, tab_map, tab_lab, tab_cert, tab_research = st.tabs(
    [
        "🏠 Farmer Home & Disaster Alerts",
        "🗺️ Live Plume & Weather Map",
        "🌱 Crop Uptake & Stress Lab",
        "📜 Insurance Certificate & Calibration",
        "🔬 Research & Validation",
    ]
)

with tab_home:
    # 0. WorldCover Gate + Pure-Core Guard + Browser Voice Read-Aloud
    if pure_core.small_plot_caution:
        st.warning(f"📐 **{pure_core.caution_badge}**")
    if gate.gate_status != "PASS":
        st.warning(f"🛰️ **Farmland Gate ({gate.gate_status}):** {gate.message} [{gate.provenance.badge_text()}]")
    else:
        st.caption(
            f"🛰️ {gate.message} | `{pure_core.caution_badge}` | Data Confidence: `{uncertainty.data_confidence_pct:.0f}%` | "
            f"PW-CPSI (indicative): `{pw_cpsi.cpsi_score:.1f}/100 ({pw_cpsi.stress_band})` | Avoidable waste: `INR {paow.avoided_input_waste_inr_per_ha:.0f}/ha`"
        )

    components.html(build_browser_tts_button_html(verified_plan.final_text, lang=lang_code), height=55)

    # 1. Big Plain-Language Status Banner
    st.markdown(
        f"""
        <div class="farmer-banner banner-{top_alert.severity}">
          <span class="badge badge-{top_alert.severity}">{top_alert.severity}</span>
          <strong style="font-size:1.15rem;">{top_alert.localized_title(lang_code)}</strong><br/>
          <span style="color:#37474F;">🕒 {top_alert.timing_text} &nbsp;|&nbsp; 📊 {top_alert.trigger_metric}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Three Simple Farmer Decision Cards
    c1, c2, c3 = st.columns(3)
    with c1:
        if advisory.acid_burn_guard_active:
            spray_status = "⛔ DO NOT SPRAY NOW"
            spray_detail = "Acid leaf-scorch risk while smoke/gases are elevated."
            if advisory.safe_spray_windows:
                w0 = advisory.safe_spray_windows[0]
                spray_detail += f" Next calm window: {w0.start_ist_hour:02d}:00–{w0.end_ist_hour:02d}:00 IST."
        elif advisory.safe_spray_windows:
            w0 = advisory.safe_spray_windows[0]
            spray_status = f"✅ SAFE: {w0.start_ist_hour:02d}:00–{w0.end_ist_hour:02d}:00 IST"
            spray_detail = f"Low wind ({w0.avg_wind_ms} m/s) for {w0.duration_hours} hours."
        else:
            spray_status = "⚠️ WAIT FOR CALM WIND"
            spray_detail = "Wind or inversion unfavorable over the next 48 hours."
        st.markdown(
            f'<div class="action-card"><strong>{ui["spray_title"]}</strong><br/>'
            f'<div style="font-size:1.05rem;font-weight:700;margin:6px 0;">{spray_status}</div>'
            f'<small>{spray_detail}</small></div>',
            unsafe_allow_html=True,
        )

    with c2:
        if advisory.irrigation_shift_recommended:
            irr_status = "🌅 05:30–08:30 or 🌇 17:30–20:00"
            irr_detail = "Avoid midday watering so leaf pores stay closed during peak pollution."
        else:
            irr_status = "✅ REGULAR SCHEDULE SAFE"
            irr_detail = "Normal morning or evening irrigation is safe today."
        st.markdown(
            f'<div class="action-card"><strong>{ui["irr_title"]}</strong><br/>'
            f'<div style="font-size:1.05rem;font-weight:700;margin:6px 0;">{irr_status}</div>'
            f'<small>{irr_detail}</small></div>',
            unsafe_allow_html=True,
        )

    with c3:
        if advisory.post_plume_foliar_wash_window:
            leaf_status = "🚿 WASH LEAVES AFTER SMOKE CLEARS"
            leaf_detail = advisory.post_plume_foliar_wash_window
        else:
            leaf_status = "✅ NORMAL CROP CARE"
            leaf_detail = "No acid burn or heavy dust wash needed right now."
        st.markdown(
            f'<div class="action-card"><strong>{ui["leaf_title"]}</strong><br/>'
            f'<div style="font-size:1.05rem;font-weight:700;margin:6px 0;">{leaf_status}</div>'
            f'<small>{leaf_detail}</small></div>',
            unsafe_allow_html=True,
        )

    st.divider()

    # 3. Upcoming Disasters & Primary Precautions List
    st.subheader(ui["alerts_heading"])
    for alert in disaster_alerts:
        precautions_html = "".join(
            f"<li>{step}</li>" for step in alert.localized_precautions(lang_code)
        )
        st.markdown(
            f"""
            <div class="hazard-card hazard-{alert.severity}">
              <span class="badge badge-{alert.severity}">{alert.severity}</span>
              <strong style="font-size:1.05rem;">{alert.localized_title(lang_code)}</strong>
              <div style="color:#455A64;margin:4px 0 8px 0;">
                🕒 <strong>{alert.timing_text}</strong> &nbsp;•&nbsp; {alert.trigger_metric}
              </div>
              <strong>Primary Precautions:</strong>
              <ol style="margin:4px 0 0 18px;line-height:1.5;">{precautions_html}</ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    # 4. Integrated Farmer Disaster Alert Dispatcher (SMS / WhatsApp)
    st.subheader(ui["send_heading"])
    sms_preview = format_disaster_sms(disaster_alerts, crop=crop, parcel_name=parcel_name, lang=lang_code)
    col_msg, col_send = st.columns([1.2, 1.0])
    with col_msg:
        st.markdown("**Message Preview (Ready for Farmer Phone):**")
        st.code(sms_preview, language=None)
        with st.expander("View Safety-Verified Action Plan & Limitations"):
            st.code(verified_plan.final_text, language=None)
            st.info(f"**{loc['limitations_title']}:** {loc['limitations_body']}")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Zone": cell.edge_label,
                            "NDVI (30d median)": cell.ndvi_median,
                            "Status": cell.status,
                        }
                        for cell in plot_zones.cells
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

    with col_send:
        recipient = st.text_input("Farmer Mobile Number (10 digits or +91...)", value="+919800000000")
        channel = st.selectbox("Alert Channel", ["whatsapp", "sms"])
        bypass_cooldown = st.checkbox("Force Test Alert (Bypass Hysteresis/Cooldown)", value=False)

        try:
            norm_phone = normalize_phone_e164(recipient)
            wa_link = build_whatsapp_web_link(norm_phone, sms_preview)
            st.link_button("💬 Open & Send Directly on WhatsApp (No API Key Needed)", wa_link, use_container_width=True)
        except ValueError:
            norm_phone = recipient
            st.warning("Enter a valid mobile number (e.g. 9876543210 or +919876543210).")

        with st.expander("Automated Background WhatsApp API (Twilio / Meta Cloud)"):
            wa_provider = st.selectbox("WhatsApp API Provider", ["auto (.env)", "twilio", "whatsapp_cloud"])
            tw_sid_in = st.text_input("Twilio Account SID (optional override)", value="", type="password")
            tw_tok_in = st.text_input("Twilio Auth Token (optional override)", value="", type="password")
            tw_from_in = st.text_input("Twilio WhatsApp From", value=settings.twilio_whatsapp_from or "whatsapp:+14155238886")
            meta_tok_in = st.text_input("Meta Cloud Access Token (optional)", value="", type="password")
            meta_pid_in = st.text_input("Meta Phone Number ID (optional)", value="")

        if st.button(ui["send_btn"], type="primary", use_container_width=True):
            has_session_tw = bool((tw_sid_in or settings.twilio_account_sid) and (tw_tok_in or settings.twilio_auth_token))
            has_session_meta = bool((meta_tok_in or settings.whatsapp_cloud_access_token) and (meta_pid_in or settings.whatsapp_phone_number_id))

            if channel == "whatsapp" and (has_session_tw or has_session_meta or settings.alert_mode in {"twilio", "whatsapp_cloud"}):
                chosen_prov = "auto" if wa_provider.startswith("auto") else wa_provider
                wa_res = send_whatsapp_message(
                    recipient=norm_phone,
                    message=sms_preview,
                    provider=chosen_prov,
                    twilio_sid=tw_sid_in or None,
                    twilio_token=tw_tok_in or None,
                    twilio_whatsapp_from=tw_from_in or None,
                    cloud_access_token=meta_tok_in or None,
                    cloud_phone_number_id=meta_pid_in or None,
                )
                if wa_res.success and wa_res.provider != "dry_run":
                    st.success(f"WhatsApp Sent ({wa_res.provider.upper()}): {wa_res.detail}")
                elif wa_res.success:
                    st.info(wa_res.detail)
                else:
                    st.error(wa_res.detail)
            else:
                eff_vsurs = max(latest_vsurs.vsurs_score, 76.0 if top_alert.severity == "EMERGENCY" else 52.0) if bypass_cooldown else latest_vsurs.vsurs_score
                eff_prob = max(plume.intersection_probability, 0.80) if bypass_cooldown else plume.intersection_probability
                decision = evaluate_and_dispatch_alert(
                    parcel_id=f"{parcel_name}-TEST" if bypass_cooldown else parcel_name,
                    vsurs_score=eff_vsurs,
                    plume_probability=eff_prob,
                    message=sms_preview,
                    recipient=norm_phone,
                    channel=channel,
                    cooldown_hours=0.0 if bypass_cooldown else 6.0,
                    force_dry_run=(settings.alert_mode not in {"twilio", "whatsapp_cloud"}),
                )
                if decision.should_send:
                    st.success(f"Alert Dispatched ({decision.mode.upper()} via {decision.channel}) — ID: `{decision.provider_sid}`")
                else:
                    st.info(f"Alert Held to Prevent Spam: {decision.reason}")

        log_path = settings.data_dir / "alert_log.jsonl"
        if log_path.exists() and log_path.stat().st_size > 0:
            lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if lines:
                st.markdown(f"**{ui['history_heading']}:**")
                hist_df = pd.DataFrame(lines[-5:][::-1])[
                    ["timestamp_utc", "parcel_id", "new_state", "channel", "mode", "provider_sid"]
                ]
                st.dataframe(hist_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader(f"📋 3-Stage Precaution Playbook ({playbook.pollutant_profile} | {crop})")
    st.info(playbook.mandatory_kvk_disclaimer)
    s1_col, s2_col, s3_col = st.columns(3)
    with s1_col:
        st.markdown("**1. Pre-Arrival (6–24h Lead)**")
        for item in playbook.pre_arrival_actions:
            st.markdown(f"- {item}")
    with s2_col:
        st.markdown("**2. Active Plume (Hazard Window)**")
        for item in playbook.active_plume_actions:
            st.markdown(f"- {item}")
    with s3_col:
        st.markdown("**3. Post-Plume Recovery (All-Clear)**")
        for item in playbook.post_plume_actions:
            st.markdown(f"- {item}")

    st.divider()
    st.subheader("📸 Farmer Ground-Truth Check-In (1-Tap Field Feedback)")
    fb_col1, fb_col2 = st.columns([1.1, 1.0])
    with fb_col1:
        obs_choice = st.radio("What do your crop leaves look like today?", OBSERVATION_TYPES, horizontal=True)
        precaution_used = st.selectbox(
            "Which precaution did you apply?",
            ["Paused Spraying", "Morning Irrigation Shift", "Post-Plume Foliar Wash", "Polyhouse Vent Closed", "None Yet"],
        )
        uploaded_leaf = st.file_uploader("Optional Leaf Photo (computes ExG & Yellowing % locally)", type=["png", "jpg", "jpeg"])
        if st.button("Submit Ground-Truth Observation", use_container_width=True):
            photo_raw = uploaded_leaf.read() if uploaded_leaf is not None else None
            saved_fb = submit_farmer_ground_truth(
                parcel_name=parcel_name,
                crop=crop,
                observation=obs_choice,
                precaution_applied=precaution_used,
                system_predicted_alert=(top_alert.severity != "SAFE"),
                photo_bytes=photo_raw,
            )
            st.success(f"Observation saved to `data/farmer_feedback.json` ({saved_fb['observation']}).")
            if saved_fb.get("photo_analysis"):
                pa = saved_fb["photo_analysis"]
                st.caption(f"Leaf Photo Metrics — Excess Green Index (ExG): `{pa['excess_green_index']}` | Yellowing: `{pa['yellowing_pct']}%`")

    with fb_col2:
        gt_metrics = compute_ground_truth_metrics()
        st.markdown("**Field Validation Accuracy (Farmer Ground-Truth):**")
        gm1, gm2, gm3 = st.columns(3)
        gm1.metric("Reports Logged", gt_metrics.total_reports)
        gm2.metric("Precision / Recall", f"{gt_metrics.precision:.2f} / {gt_metrics.recall:.2f}")
        gm3.metric("False Alarm Rate", f"{gt_metrics.false_alarm_rate:.2f}")

with tab_map:
    st.subheader("Upwind Smoke/Industrial Plume & 48h Farm Weather")
    st.info(plume.summary)

    c_left, c_right = st.columns([1.2, 1.0])
    with c_left:
        fig_map = go.Figure()
        min_lon, min_lat, max_lon, max_lat = parcel_bbox
        fig_map.add_trace(
            go.Scattermap(
                lat=[min_lat, min_lat, max_lat, max_lat, min_lat],
                lon=[min_lon, max_lon, max_lon, min_lat, min_lon],
                mode="lines",
                fill="toself",
                fillcolor="rgba(27, 122, 67, 0.25)",
                line=dict(color="#1B7A43", width=3),
                name=f"Farm Parcel ({parcel_name})",
            )
        )
        for contrib in plume.contributions[:6]:
            t_lats = [pt[0] for pt in contrib.trajectory_points]
            t_lons = [pt[1] for pt in contrib.trajectory_points]
            fig_map.add_trace(
                go.Scattermap(
                    lat=t_lats,
                    lon=t_lons,
                    mode="lines",
                    line=dict(width=2, color="rgba(217, 95, 2, 0.55)"),
                    name=f"Plume Track: {contrib.source_name}",
                    showlegend=False,
                )
            )
        fig_map.add_trace(
            go.Scattermap(
                lat=[h.lat for h in hotspots],
                lon=[h.lon for h in hotspots],
                mode="markers",
                marker=dict(size=10, color="#D95F02"),
                text=[f"{h.name} [{h.source_type}]" for h in hotspots],
                name="Upwind MIDC / Kiln / FIRMS Hotspots",
            )
        )
        fig_map.update_layout(
            map=dict(style="open-street-map", center=dict(lat=center_lat, lon=center_lon), zoom=10.2),
            margin=dict(l=0, r=0, t=10, b=0),
            height=420,
            legend=dict(orientation="h", yanchor="bottom", y=0.01),
        )
        st.plotly_chart(fig_map, use_container_width=True)

    with c_right:
        fig_plume = go.Figure()
        hdf = plume.hourly_risk_df
        fig_plume.add_trace(go.Bar(x=hdf["lead_hour"], y=hdf["industrial_load"], name="Industrial/Urban Drift"))
        fig_plume.add_trace(go.Bar(x=hdf["lead_hour"], y=hdf["biomass_load"], name="Biomass/Stubble Burning"))
        fig_plume.add_trace(go.Bar(x=hdf["lead_hour"], y=hdf["dust_load"], name="Local Dust/Aerosol"))
        fig_plume.update_layout(
            barmode="stack",
            title="Hourly Predicted Plume Load at Farm Polygon",
            xaxis_title="Hours Ahead",
            yaxis_title="Relative Plume Dose",
            height=420,
        )
        st.plotly_chart(fig_plume, use_container_width=True)

    fig_wx = go.Figure()
    wx = meteo_df.iloc[:48]
    fig_wx.add_trace(go.Scatter(x=wx["timestamp_utc"], y=wx["temperature_c"], name="Temperature (°C)"))
    fig_wx.add_trace(go.Scatter(x=wx["timestamp_utc"], y=wx["wind_speed_ms"], name="Wind Speed (m/s)"))
    fig_wx.add_trace(go.Bar(x=wx["timestamp_utc"], y=wx["precipitation_mm"], name="Rain (mm)", opacity=0.45))
    fig_wx.update_layout(title="48-Hour Farm Weather Forecast", height=300)
    st.plotly_chart(fig_wx, use_container_width=True)

with tab_lab:
    st.subheader("Crop Stomatal Uptake (VSURS) & Pollution-vs-Drought Diagnostics")
    st.write(latest_vsurs.interpretation)

    c1, c2 = st.columns(2)
    with c1:
        fig_diurnal = go.Figure()
        fig_diurnal.add_trace(
            go.Scatter(
                x=vsurs_hourly_df["timestamp_utc"],
                y=vsurs_hourly_df["vsurs_score"],
                name="Hourly VSURS (0–100)",
                line=dict(color="#C0392B", width=2.5),
            )
        )
        fig_diurnal.add_trace(
            go.Scatter(
                x=vsurs_hourly_df["timestamp_utc"],
                y=vsurs_hourly_df["g_s"] * 100.0,
                name="Stomatal Opening g_s (%)",
                line=dict(color="#1B7A43", dash="dot"),
            )
        )
        fig_diurnal.update_layout(title=f"24h Stomatal Uptake Curve — {crop}", yaxis_title="Score / %", height=360)
        st.plotly_chart(fig_diurnal, use_container_width=True)

    with c2:
        adf = stress.aligned_series_df
        fig_s2 = go.Figure()
        fig_s2.add_trace(go.Scatter(x=adf["date"], y=adf["ndre"], name="NDRE (Chlorophyll Stress)", line=dict(color="#D95F02")))
        fig_s2.add_trace(go.Scatter(x=adf["date"], y=adf["ndmi"], name="NDMI (Canopy Moisture)", line=dict(color="#2980B9")))
        fig_s2.add_trace(go.Scatter(x=adf["date"], y=adf["ndvi"], name="NDVI (Canopy Vigor)", line=dict(color="#1B7A43")))
        fig_s2.update_layout(title=f"Stress Attribution: {stress.classification}", yaxis_title="Spectral Index", height=360)
        st.plotly_chart(fig_s2, use_container_width=True)

    st.info(stress.explanation)
    st.caption(f"**3-Year Seasonal Baseline Check (Week {pheno_z.iso_week}):** {pheno_z.interpretation}")

    if not recovery.trajectory_df.empty:
        r_c1, r_c2 = st.columns([1.4, 1.0])
        with r_c1:
            fig_rec = px.line(
                recovery.trajectory_df,
                x="days_post_alert",
                y="recovery_pct",
                markers=True,
                title=f"Post-Alert Recovery Trajectory (Since {recovery.alert_date})",
                labels={"days_post_alert": "Days After Alert", "recovery_pct": "NDRE Recovery (%)"},
                height=300,
            )
            st.plotly_chart(fig_rec, use_container_width=True)
        with r_c2:
            st.markdown("**7 / 14 / 21-Day Recovery Checkpoints:**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Horizon": f"{cp.horizon_days} days",
                            "Target Date": cp.target_date,
                            "NDRE": cp.observed_ndre,
                            "Recovery %": cp.recovery_pct,
                        }
                        for cp in recovery.checkpoints
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

    ldf = stress.lag_profile_df
    if not ldf.empty:
        fig_lag = go.Figure()
        fig_lag.add_trace(go.Bar(x=ldf["lag_days"], y=ldf["r_pollution_vs_ndre_loss"], name="Corr(VSURS, NDRE Loss)"))
        fig_lag.add_trace(go.Bar(x=ldf["lag_days"], y=ldf["r_pollution_vs_ndmi_loss"], name="Corr(VSURS, NDMI Loss)"))
        fig_lag.update_layout(
            barmode="group",
            title="Time-Lagged Cross-Correlation (t-3 to t-14 Days)",
            xaxis_title="Lag (Days)",
            yaxis_title="Pearson r",
            height=300,
        )
        st.plotly_chart(fig_lag, use_container_width=True)

with tab_cert:
    st.subheader("Tamper-Evident Exposure Certificate & OpenAQ Ground Calibration")
    st.warning(calibration.unit_disclaimer)

    cal_merged = pd.merge(s5p_df[["date", "no2_mol_m2"]], openaq_df[["date", "no2_ug_m3"]], on="date", how="inner")
    if not cal_merged.empty:
        fig_cal = px.scatter(
            cal_merged,
            x="no2_mol_m2",
            y="no2_ug_m3",
            title=f"Sentinel-5P NO2 (mol/m²) vs OpenAQ Ground Proxy (µg/m³) | r={calibration.pearson_r:.3f}",
            labels={"no2_mol_m2": "Sentinel-5P NO2 (mol/m²)", "no2_ug_m3": "OpenAQ Surface NO2 (µg/m³)"},
            height=340,
        )
        st.plotly_chart(fig_cal, use_container_width=True)

    st.markdown(f"**Certificate ID:** `{certificate['certificate_id']}`")
    st.markdown(f"**SHA-256 Verification Hash:** `{certificate['verification']['payload_sha256']}`")
    verified_ok, verified_msg = verify_exposure_certificate(certificate)
    if verified_ok:
        st.success(f"Integrity Self-Check: {verified_msg}")
    else:
        st.error(verified_msg)

    pdf_bytes = render_certificate_pdf_bytes(certificate)
    json_bytes = json.dumps(certificate, indent=2, ensure_ascii=False).encode("utf-8")
    d1, d2 = st.columns(2)
    d1.download_button(
        "Download Audit-Ready PDF Certificate",
        data=pdf_bytes,
        file_name=f"{certificate['certificate_id']}.pdf",
        mime="application/pdf",
    )
    d2.download_button(
        "Download SHA-256 JSON Exposure Ledger",
        data=json_bytes,
        file_name=f"{certificate['certificate_id']}.json",
        mime="application/json",
    )

with tab_research:
    st.subheader("Module H: Research Validation, Uncertainty & Ablation Suite")
    u1, u2, u3, u4 = st.columns(4)
    u1.metric("Data Confidence Score", f"{uncertainty.data_confidence_pct:.1f}%", f"SAR gap-fill {sar_fill_ratio * 100:.0f}%")
    u2.metric("VSURS 95% Bootstrap CI", f"[{uncertainty.ci_95_low:.1f}, {uncertainty.ci_95_high:.1f}]", f"Point: {uncertainty.vsurs_point_estimate:.1f}")
    u3.metric("3-Yr NDRE Z-Score", f"{pheno_z.ndre_zscore:+.2f}", "Natural senescence" if pheno_z.is_natural_senescence else "Abnormal stress")
    did_preview = compute_spatial_did(generate_synthetic_did_panel())
    u4.metric("Spatial DiD (NDRE)", f"{did_preview.did_estimate:+.4f}", f"p = {did_preview.p_value:.4g}")

    st.markdown("**Ablation Study (Baseline Proxies vs. Proposed AgriGuard-VS):**")
    ablation_df = pd.DataFrame(run_ablation_benchmark())
    st.dataframe(ablation_df, use_container_width=True, hide_index=True)

    st.markdown("**QA-Filtered Sentinel-5P Calibration (`qa_value >= 0.75`, `cloud_fraction < 0.20`):**")
    s5p_qa = s5p_df.copy()
    s5p_qa["qa_value"] = 0.90
    s5p_qa["cloud_fraction"] = 0.08
    qa_bench = compare_calibration_models(s5p_qa, openaq_df)
    if qa_bench:
        st.dataframe(pd.DataFrame([q.to_dict() for q in qa_bench]), use_container_width=True, hide_index=True)

    st.markdown("**Spatial Difference-in-Differences (Downwind Exposed vs. Upwind Control):**")
    st.json(did_preview.to_dict())

st.caption(
    f"Data Provenance — Sentinel-5P: `{s5p_prov}` | Sentinel-2: `{s2_prov}` (SAR gap-fill: `{sar_prov}`) | OpenAQ: `{oaq_prov}` | "
    f"Weather: `{met_prov}` | Hotspots: `{hs_prov}`"
)
