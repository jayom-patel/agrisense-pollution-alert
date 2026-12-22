"""Tests for Module D: Prescriptive Advisor, EN/MR/HI Translator, and Hysteresis Alert Dispatcher."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from src.advisory.action_advisor import generate_agronomic_advisory
from src.advisory.alert_dispatcher import evaluate_and_dispatch_alert
from src.advisory.translator import render_farmer_advisory
from src.models.plume_forecaster import forecast_plume_intersection
from src.models.stomatal_risk_engine import compute_vsurs


def test_advisory_acid_burn_guard_and_multilingual_output(sample_parcel, sample_hotspots, synthetic_meteo_48h):
    plume = forecast_plume_intersection(sample_parcel.bbox, hotspots=sample_hotspots, meteo_df=synthetic_meteo_48h)
    vsurs = compute_vsurs(
        no2_mol_m2=1.5e-4,
        so2_mol_m2=5.2e-4,
        o3_mol_m2=0.145,
        aer_ai=1.5,
        temp_c=27.0,
        relative_humidity_pct=55.0,
        ist_hour=11,
        crop="Grapes",
        growth_stage="Flowering/Pollination",
    )
    plan = generate_agronomic_advisory(vsurs, plume, synthetic_meteo_48h, so2_mol_m2=5.2e-4, no2_mol_m2=1.5e-4)

    assert plan.acid_burn_guard_active is True
    assert plan.post_plume_foliar_wash_window is not None
    assert len(plan.action_checklist) >= 2

    msg_en = render_farmer_advisory(plan, vsurs, plume, lang="en")
    msg_mr = render_farmer_advisory(plan, vsurs, plume, lang="mr")
    msg_hi = render_farmer_advisory(plan, vsurs, plume, lang="hi")

    assert "VSURS" in msg_en
    assert "द्राक्षे" in msg_mr or "पाने" in msg_mr
    assert "अंगूर" in msg_hi or "सिंचाई" in msg_hi


def test_alert_dispatcher_hysteresis_and_cooldown(tmp_path):
    state_file = tmp_path / "alert_state.json"
    log_file = tmp_path / "alert_log.jsonl"
    t0 = datetime(2026, 12, 4, 8, 0, tzinfo=timezone.utc)

    # 1. Escalate NORMAL -> WATCH: must send
    d1 = evaluate_and_dispatch_alert(
        parcel_id="Parcel-A",
        vsurs_score=52.0,
        plume_probability=0.55,
        message="Watch alert",
        now_utc=t0,
        state_file=state_file,
        log_file=log_file,
        force_dry_run=True,
    )
    assert d1.new_state == "WATCH"
    assert d1.should_send is True

    # 2. Slight dip to 38 stays in WATCH due to hysteresis (<32 needed for NORMAL) and suppresses duplicate
    d2 = evaluate_and_dispatch_alert(
        parcel_id="Parcel-A",
        vsurs_score=38.0,
        plume_probability=0.35,
        message="Still watch",
        now_utc=t0 + timedelta(hours=1),
        state_file=state_file,
        log_file=log_file,
        force_dry_run=True,
    )
    assert d2.new_state == "WATCH"
    assert d2.should_send is False

    # 3. Escalate WATCH -> CRITICAL: must send immediately
    d3 = evaluate_and_dispatch_alert(
        parcel_id="Parcel-A",
        vsurs_score=76.0,
        plume_probability=0.80,
        message="Critical alert",
        now_utc=t0 + timedelta(hours=2),
        state_file=state_file,
        log_file=log_file,
        force_dry_run=True,
    )
    assert d3.new_state == "CRITICAL"
    assert d3.should_send is True

    # 4. Duplicate CRITICAL within 6h cooldown is suppressed
    d4 = evaluate_and_dispatch_alert(
        parcel_id="Parcel-A",
        vsurs_score=78.0,
        plume_probability=0.82,
        message="Critical repeat",
        now_utc=t0 + timedelta(hours=3),
        state_file=state_file,
        log_file=log_file,
        force_dry_run=True,
    )
    assert d4.should_send is False
