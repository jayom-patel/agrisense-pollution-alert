"""P1 verification tests: PW-CPSI, PAOW, Safety Verifier (200+ plans), FastAPI, and Adapters."""

from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from agrisense.delivery.adapters import get_delivery_adapter
from agrisense.dss.paow import OPERATIONS, optimize_operation_windows
from agrisense.fusion.pw_cpsi import compute_pw_cpsi, run_stage_weight_sensitivity
from agrisense.i18n.verifier import (
    build_action_plan_facts,
    verify_and_render_advisory,
)
from api.main import app
from scripts.run_daily_plans import run_daily_batch
from src.advisory.action_advisor import generate_agronomic_advisory
from src.config import GROWTH_STAGES, SUPPORTED_CROPS
from src.models.plume_forecaster import forecast_plume_intersection
from src.models.stomatal_risk_engine import compute_vsurs


def test_pw_cpsi_deterministic_indicative_and_sensitivity(synthetic_haveli_data):
    s5p_df = synthetic_haveli_data["s5p"]
    res = compute_pw_cpsi(s5p_df, crop="Grapes", growth_stage="Flowering/Pollination", window_days=14)
    assert 0.0 <= res.cpsi_score <= 100.0
    assert res.is_indicative is True
    assert res.indicative_yield_at_risk_pct[0] <= res.indicative_yield_at_risk_pct[1]
    assert "INDICATIVE" in res.uncertainty_note

    sens = run_stage_weight_sensitivity(s5p_df, crop="Grapes", growth_stage="Flowering/Pollination")
    assert len(sens) == 3
    assert sens[0]["cpsi_score"] <= sens[1]["cpsi_score"] <= sens[2]["cpsi_score"]

    empty_res = compute_pw_cpsi(pd.DataFrame(), crop="Grapes")
    assert empty_res.stress_band == "Unknown"
    assert empty_res.provenance.confidence == "unknown"


def test_paow_five_operations_rainfast_and_waste_avoided(synthetic_meteo_48h, sample_parcel, sample_hotspots):
    plume = forecast_plume_intersection(sample_parcel.bbox, hotspots=sample_hotspots, meteo_df=synthetic_meteo_48h)
    paow = optimize_operation_windows(
        synthetic_meteo_48h,
        plume_hourly_df=plume.hourly_risk_df,
        crop="Tomato",
        growth_stage="Flowering/Pollination",
        rainfast_class="systemic_6h",
        aer_ai=1.1,
    )
    assert set(paow.windows_by_operation.keys()) == set(OPERATIONS)
    # Leaf wash must be blocked during Flowering/Pollination
    assert paow.windows_by_operation["leaf_wash"] == []
    assert paow.avoided_input_waste_inr_per_ha >= 0.0
    assert paow.avoided_water_waste_l_per_ha > 0.0


def test_safety_verifier_over_200_plans_and_rejection_guards(synthetic_meteo_48h, sample_parcel, sample_hotspots):
    plume = forecast_plume_intersection(sample_parcel.bbox, hotspots=sample_hotspots, meteo_df=synthetic_meteo_48h)
    checked = 0
    for crop in SUPPORTED_CROPS:
        for stage in GROWTH_STAGES:
            for unknown_flag in (False, True):
                for rainfast in ("fast_1h", "standard_4h"):
                    vsurs = compute_vsurs(1.4e-4, 4.8e-4, 0.14, 1.5, 28.0, 52.0, 11, crop, stage)
                    adv = generate_agronomic_advisory(vsurs, plume, synthetic_meteo_48h, so2_mol_m2=4.8e-4, no2_mol_m2=1.4e-4)
                    paow = optimize_operation_windows(synthetic_meteo_48h, plume.hourly_risk_df, crop=crop, growth_stage=stage, rainfast_class=rainfast)
                    cpsi = compute_pw_cpsi(pd.DataFrame({"date": ["2026-12-04"], "no2_mol_m2": [1.4e-4], "aer_ai": [1.5]}), crop, stage)
                    facts = build_action_plan_facts(adv, paow, cpsi, is_data_unknown_or_stale=unknown_flag)

                    for lang in ("en", "hi", "mr"):
                        res = verify_and_render_advisory(facts, lang=lang)
                        assert res.passed is True, f"Failed for {crop}/{stage}/{lang}: {res.missing_atom_ids}"
                        checked += 1

    assert checked >= 200

    # Test rejection of missing safety atom and banned pesticide brand/dose
    bad = verify_and_render_advisory(facts, candidate_text="Spray Roundup 5 ml/L now.", lang="en")
    assert bad.passed is False
    assert bad.used_fallback_template is True
    assert len(bad.banned_matches) >= 1
    assert "label" in bad.final_text.lower()


def test_fastapi_plan_and_adapters_and_daily_batch(tmp_path):
    client = TestClient(app)
    h = client.get("/health")
    assert h.status_code == 200 and h.json()["status"] == "ok"

    rules_resp = client.get("/v1/rules")
    assert rules_resp.status_code == 200
    assert "crops" in rules_resp.json()

    resp = client.post(
        "/v1/plan",
        json={
            "geojson": {
                "type": "Polygon",
                "coordinates": [[[74.045, 18.455], [74.085, 18.455], [74.085, 18.495], [74.045, 18.495], [74.045, 18.455]]],
            },
            "crop": "Grapes",
            "growth_stage": "Flowering/Pollination",
            "language": "mr",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["landcover_gate"]["gate_status"] == "PASS"
    assert len(body["plot_zones"]["cells"]) == 9
    assert body["pw_cpsi"]["is_indicative"] is True
    assert body["verified_advisory"]["passed"] is True

    for ch in ("dry_run", "sms", "whatsapp_voice", "ivr"):
        adapter = get_delivery_adapter(ch)
        if hasattr(adapter, "log_path"):
            adapter.log_path = tmp_path / f"{ch}.jsonl"
        receipt = adapter.send("+919800000000", "Test advisory", lang="mr")
        assert receipt.delivered is True

    batch_files = run_daily_batch(output_dir=tmp_path / "daily", prefer_live=False, lang="mr")
    assert len(batch_files) == 4
