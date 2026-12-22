"""P2 & P3 verification tests: F2 downscaler CV, F4 wash-or-wait, F5 edge alerts, F7 DPDP feedback, F8 k-anonymity."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from agrisense.delivery.feedback import (
    allow_alert_under_budget,
    delete_farmer_feedback,
    record_farmer_feedback,
)
from agrisense.dss.wash_or_wait import evaluate_wash_or_wait
from agrisense.fusion.downscaler import fit_ridge_downscaler, predict_downscaled_exposure
from agrisense.fusion.phenology import estimate_growth_stage_from_ndvi
from agrisense.fusion.smoke_arrival import (
    build_smoke_edge_alert,
    evaluate_smoke_alert_precision_recall,
)
from agrisense.reports.community_view import aggregate_village_risks
from scripts.reproduce_paper_figures import reproduce_all


def test_downscaler_cloud_gap_uncertainty_and_reproduce_loso_cv(tmp_path):
    summary = reproduce_all(output_path=tmp_path / "paper_summary.json")
    assert (tmp_path / "paper_summary.json").exists()
    cv_rows = {row["model_name"]: row for row in summary["f2_loso_cv"]}
    ridge_rmse = cv_rows["AgriSense Ridge Downscaler"]["rmse"]
    assert ridge_rmse < cv_rows["Baseline: Nearest Station"]["rmse"]
    assert ridge_rmse < cv_rows["Baseline: Raw S5P Linear"]["rmse"]
    assert summary["f3_paow_12month_backtest"]["paow_flagged_risky_hours"] > 0

    train = pd.DataFrame(
        {
            "no2_mol_m2": [3e-5, 6e-5, 9e-5, 1.2e-4, 1.5e-4],
            "wind_speed_ms": [3.5, 2.8, 2.2, 1.8, 1.5],
            "pblh_m": [900.0, 750.0, 600.0, 450.0, 350.0],
            "built_up_pct": [15.0, 25.0, 40.0, 55.0, 70.0],
            "ground_no2_ug_m3": [18.0, 30.0, 44.0, 58.0, 72.0],
        }
    )
    beta, sigma = fit_ridge_downscaler(train)
    clear_est = predict_downscaled_exposure(beta, sigma, 9e-5, cloud_fraction=0.05, is_satellite_available=True)
    cloudy_est = predict_downscaled_exposure(beta, sigma, 9e-5, cloud_fraction=0.80, is_satellite_available=False)

    assert cloudy_est.cloud_gap_confidence < clear_est.cloud_gap_confidence
    assert (cloudy_est.ci_90_high_ug_m3 - cloudy_est.ci_90_low_ug_m3) > (
        clear_est.ci_90_high_ug_m3 - clear_est.ci_90_low_ug_m3
    )
    assert cloudy_est.provenance.provenance == "inferred"


def test_wash_or_wait_counterfactual_scenarios():
    rainy = pd.DataFrame({"precipitation_mm": [2.5, 3.0, 1.0]})
    dry = pd.DataFrame({"precipitation_mm": [0.0, 0.0, 0.0]})

    d_wait = evaluate_wash_or_wait(rainy, aer_ai=1.6, crop="Tomato", growth_stage="Vegetative")
    assert d_wait.recommendation == "WAIT_FOR_RAIN"
    assert d_wait.water_saved_l_per_ha > 0.0

    d_wash = evaluate_wash_or_wait(dry, aer_ai=1.6, crop="Sugarcane", growth_stage="Vegetative")
    assert d_wash.recommendation == "MANUAL_WASH"

    d_guard = evaluate_wash_or_wait(dry, aer_ai=1.6, crop="Grapes", growth_stage="Flowering/Pollination")
    assert d_guard.recommendation == "SKIP_STAGE_GUARD"

    d_clean = evaluate_wash_or_wait(dry, aer_ai=0.3, crop="Tomato", growth_stage="Vegetative")
    assert d_clean.recommendation == "NOT_NEEDED"


def test_dpdp_feedback_deletion_and_alert_budget(tmp_path):
    fb_file = tmp_path / "feedback.jsonl"
    assert record_farmer_feedback("9876543210", "P1", True, True, consent_granted=False, feedback_path=fb_file) is None

    rec = record_farmer_feedback(
        "9876543210",
        "P1",
        did_follow=True,
        did_help=True,
        consent_granted=True,
        leaf_photo_bytes=b"fake-jpeg",
        linked_exposure_cpsi=48.0,
        feedback_path=fb_file,
    )
    assert rec is not None
    assert "9876543210" not in fb_file.read_text(encoding="utf-8")  # no raw phone stored
    assert delete_farmer_feedback("9876543210", feedback_path=fb_file) == 1

    now = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)
    recent = [(now - timedelta(days=i)).strftime("%Y-%m-%dT09:00:00Z") for i in range(3)]
    ok_watch, _ = allow_alert_under_budget("WATCH", recent, weekly_non_emergency_budget=3, now_utc=now)
    ok_emg, _ = allow_alert_under_budget("EMERGENCY", recent, weekly_non_emergency_budget=3, now_utc=now)
    assert ok_watch is False
    assert ok_emg is True


def test_smoke_edge_alert_phenology_and_k_anonymous_kvk(sample_parcel, sample_hotspots, synthetic_haveli_data):
    edge = build_smoke_edge_alert(sample_parcel.bbox, hotspots=sample_hotspots, lang="mr")
    assert edge.arrival_edge != "None"
    assert "जाळू नका" in edge.no_burn_alternatives_message

    metrics = evaluate_smoke_alert_precision_recall([True, True, False, False], [True, False, False, True])
    assert metrics["precision"] == 0.5
    assert metrics["recall_hit_rate"] == 0.5

    est = estimate_growth_stage_from_ndvi(synthetic_haveli_data["s2"], farmer_override_stage="Flowering/Pollination")
    assert est.is_farmer_override is True
    assert est.effective_stage == "Flowering/Pollination"
    assert est.provenance == "inferred"

    df = pd.DataFrame(
        [
            {"village_cluster": "Uruli Kanchan", "cpsi_score": 50, "vsurs_score": 45, "dominant_hazard": "TOXIC_PLUME"},
            {"village_cluster": "Uruli Kanchan", "cpsi_score": 60, "vsurs_score": 55, "dominant_hazard": "TOXIC_PLUME"},
            {"village_cluster": "Uruli Kanchan", "cpsi_score": 55, "vsurs_score": 50, "dominant_hazard": "TOXIC_PLUME"},
            {"village_cluster": "Lone Village", "cpsi_score": 80, "vsurs_score": 75, "dominant_hazard": "TOXIC_PLUME"},
        ]
    )
    agg = aggregate_village_risks(df, k_anonymity_min=3)
    assert len(agg) == 2
    pooled = [a for a in agg if a.village_cluster.startswith("Haveli Taluka")]
    assert len(pooled) == 1 and pooled[0].suppressed_for_k_anonymity is True
