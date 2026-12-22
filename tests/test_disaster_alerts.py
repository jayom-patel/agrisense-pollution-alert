"""Tests for the Upcoming Agricultural Disaster Detector & Primary Precaution Engine."""

from __future__ import annotations

import pandas as pd

from src.advisory.action_advisor import generate_agronomic_advisory
from src.advisory.disaster_alerts import detect_upcoming_disasters, format_disaster_sms
from src.models.plume_forecaster import forecast_plume_intersection
from src.models.stomatal_risk_engine import compute_vsurs


def _meteo(temp_c: float = 26.0, rh_pct: float = 60.0, wind_ms: float = 2.0, rain_mm: float = 0.0) -> pd.DataFrame:
    hours = 24
    return pd.DataFrame(
        {
            "timestamp_utc": [f"2026-12-04T{h:02d}:00:00Z" for h in range(hours)],
            "ist_hour": [(h + 5) % 24 for h in range(hours)],
            "temperature_c": [temp_c] * hours,
            "relative_humidity_pct": [rh_pct] * hours,
            "wind_speed_ms": [wind_ms] * hours,
            "wind_dir_deg": [270.0] * hours,
            "pblh_m": [650.0] * hours,
            "precipitation_mm": [rain_mm] * hours,
        }
    )


def test_detects_storm_heat_and_plume_disasters_with_multilingual_precautions(sample_parcel, sample_hotspots):
    meteo = _meteo(temp_c=39.5, rh_pct=22.0, wind_ms=10.5, rain_mm=8.0)
    plume = forecast_plume_intersection(sample_parcel.bbox, hotspots=sample_hotspots, meteo_df=meteo, horizon_hours=24)
    vsurs = compute_vsurs(
        no2_mol_m2=1.5e-4,
        so2_mol_m2=5.2e-4,
        o3_mol_m2=0.145,
        aer_ai=1.6,
        temp_c=39.5,
        relative_humidity_pct=22.0,
        ist_hour=12,
        crop="Tomato",
        growth_stage="Flowering/Pollination",
    )
    advisory = generate_agronomic_advisory(vsurs, plume, meteo, so2_mol_m2=5.2e-4, no2_mol_m2=1.5e-4)

    alerts = detect_upcoming_disasters(plume, vsurs, advisory, meteo, aer_ai=1.6)
    hazard_ids = {a.hazard_id for a in alerts}
    assert "STORM_RAIN_SQUALL" in hazard_ids
    assert "HEAT_DRY_STRESS" in hazard_ids
    assert "TOXIC_PLUME" in hazard_ids

    for alert in alerts:
        assert len(alert.precautions_en) >= 2
        assert len(alert.precautions_mr) >= 2
        assert len(alert.precautions_hi) >= 2

    sms_mr = format_disaster_sms(alerts, crop="Tomato", parcel_name="Test Farm", lang="mr")
    sms_hi = format_disaster_sms(alerts, crop="Tomato", parcel_name="Test Farm", lang="hi")
    assert "प्राथमिक खबरदारी" in sms_mr
    assert "प्राथमिक सावधानियां" in sms_hi


def test_detects_frost_and_safe_all_clear(sample_parcel):
    cold_meteo = _meteo(temp_c=4.0, rh_pct=75.0, wind_ms=1.5, rain_mm=0.0)
    plume_clear = forecast_plume_intersection(sample_parcel.bbox, hotspots=[], meteo_df=cold_meteo, horizon_hours=24)
    vsurs_low = compute_vsurs(
        no2_mol_m2=2.5e-5,
        so2_mol_m2=1.0e-4,
        o3_mol_m2=0.115,
        aer_ai=0.2,
        temp_c=22.0,
        relative_humidity_pct=65.0,
        ist_hour=9,
        crop="Sugarcane",
        growth_stage="Vegetative",
    )
    adv_cold = generate_agronomic_advisory(vsurs_low, plume_clear, cold_meteo, so2_mol_m2=1.0e-4, no2_mol_m2=2.5e-5)
    cold_alerts = detect_upcoming_disasters(plume_clear, vsurs_low, adv_cold, cold_meteo, aer_ai=0.2)
    assert any(a.hazard_id == "COLD_FROST_STRESS" for a in cold_alerts)

    mild_meteo = _meteo(temp_c=25.0, rh_pct=60.0, wind_ms=2.0, rain_mm=0.0)
    adv_safe = generate_agronomic_advisory(vsurs_low, plume_clear, mild_meteo, so2_mol_m2=1.0e-4, no2_mol_m2=2.5e-5)
    safe_alerts = detect_upcoming_disasters(plume_clear, vsurs_low, adv_safe, mild_meteo, aer_ai=0.2)
    assert len(safe_alerts) == 1
    assert safe_alerts[0].hazard_id == "ALL_CLEAR"
    assert safe_alerts[0].severity == "SAFE"
