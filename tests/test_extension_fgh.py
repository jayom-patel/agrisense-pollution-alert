"""Unit & integration tests for Extension Modules F, G, and H."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
from PIL import Image

from experiments.benchmark_suite import run_benchmark_suite
from experiments.qa_calibration_engine import compare_calibration_models, filter_s5p_qa
from experiments.spatial_did import compute_spatial_did, generate_synthetic_did_panel
from experiments.uncertainty_engine import compute_vsurs_uncertainty
from src.advisory.ground_truth import (
    analyze_leaf_photo_bytes,
    compute_ground_truth_metrics,
    submit_farmer_ground_truth,
)
from src.advisory.precaution_engine import build_three_stage_playbook
from src.ingestion.sar_gap_filler import (
    apply_inward_buffer_guard,
    fetch_sentinel1_sar_series,
    gap_fill_optical_with_sar,
)
from src.models.plume_forecaster import forecast_plume_intersection
from src.models.recovery_tracker import (
    compute_3yr_phenology_zscore,
    compute_post_alert_recovery,
)


def test_sar_gap_fill_triggers_over_20pct_cloud_and_pure_core_guard():
    # Small plot (< 0.25 ha) must trigger Small-Plot Mixed-Pixel Caution
    tiny_poly = {
        "type": "Polygon",
        "coordinates": [
            [
                [74.0500, 18.4600],
                [74.0503, 18.4600],
                [74.0503, 18.4603],
                [74.0500, 18.4603],
                [74.0500, 18.4600],
            ]
        ],
    }
    tiny_res = apply_inward_buffer_guard(tiny_poly, inward_buffer_m=10.0)
    assert tiny_res.small_plot_caution is True
    assert "Small-Plot Mixed-Pixel Caution" in tiny_res.caution_badge
    assert tiny_res.core_area_ha < tiny_res.original_area_ha

    # Large plot (~12 ha) must NOT trigger small-plot caution
    large_res = apply_inward_buffer_guard((73.960, 18.490, 73.995, 18.525), inward_buffer_m=10.0)
    assert large_res.small_plot_caution is False
    assert large_res.core_area_ha < large_res.original_area_ha

    sar_df, _ = fetch_sentinel1_sar_series(days=20, prefer_live=False)
    s2_df = pd.DataFrame(
        {
            "date": sar_df["date"],
            "ndvi": np.linspace(0.55, 0.65, 20),
            "ndre": np.linspace(0.40, 0.48, 20),
            "ndmi": np.full(20, 0.32),
            "cloud_pct": [5.0] * 14 + [45.0, 60.0, 5.0, 80.0, 10.0, 55.0],
        }
    )
    filled = gap_fill_optical_with_sar(s2_df, sar_df, cloud_threshold_pct=20.0)
    cloudy_sources = filled.loc[filled["cloud_pct"] > 20.0, "source"].unique().tolist()
    clear_sources = filled.loc[filled["cloud_pct"] <= 20.0, "source"].unique().tolist()
    assert cloudy_sources == ["SAR_GAP_FILLED"]
    assert clear_sources == ["OPTICAL_S2"]


def test_3yr_phenology_zscore_recovery_and_ground_truth_checkin(tmp_path, synthetic_haveli_data):
    s2_df = synthetic_haveli_data["s2"]
    z_res = compute_3yr_phenology_zscore(s2_df)
    assert 1 <= z_res.iso_week <= 53
    assert isinstance(z_res.is_natural_senescence, bool)

    rec = compute_post_alert_recovery(s2_df)
    assert len(rec.checkpoints) == 3
    assert [c.horizon_days for c in rec.checkpoints] == [7, 14, 21]

    # Create synthetic yellowish leaf image in memory
    img = Image.new("RGB", (64, 64), color=(190, 185, 45))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    photo_metrics = analyze_leaf_photo_bytes(buf.getvalue())
    assert photo_metrics.yellowing_pct > 50.0

    fb_path = tmp_path / "farmer_feedback.json"
    submit_farmer_ground_truth(
        "Uruli Plot", "Grapes", "Chlorosis/Yellowing", "Paused Spraying", True, photo_bytes=buf.getvalue(), feedback_path=fb_path
    )
    submit_farmer_ground_truth(
        "Uruli Plot", "Grapes", "No Damage", "None Yet", False, feedback_path=fb_path
    )
    metrics = compute_ground_truth_metrics(fb_path)
    assert metrics.total_reports == 2
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.false_alarm_rate == 0.0


def test_three_stage_precaution_playbook_triggers(sample_parcel, sample_hotspots, synthetic_meteo_48h):
    plume = forecast_plume_intersection(sample_parcel.bbox, hotspots=sample_hotspots, meteo_df=synthetic_meteo_48h)
    for lang in ("en", "mr", "hi"):
        pb = build_three_stage_playbook(
            crop="Grapes",
            vsurs_score=68.0,
            no2_mol_m2=1.4e-4,
            so2_mol_m2=4.6e-4,
            o3_mol_m2=0.142,
            aer_ai=1.5,
            plume=plume,
            meteo_df=synthetic_meteo_48h,
            lang=lang,
        )
        assert pb.acid_burn_lockout_active is True
        assert pb.upwind_polyhouse_vent_side != ""
        assert len(pb.pre_arrival_actions) >= 1
        assert len(pb.active_plume_actions) == 3
        assert len(pb.post_plume_actions) == 3
        assert "KVK" in pb.mandatory_kvk_disclaimer


def test_uncertainty_qa_calibration_spatial_did_and_benchmark_export(tmp_path, synthetic_haveli_data):
    unc = compute_vsurs_uncertainty(
        vsurs_score=62.0,
        cloud_cover_pct=30.0,
        satellite_revisit_lag_days=3.0,
        sar_gap_fill_ratio=0.25,
        openaq_distance_km=16.4,
    )
    assert 0.0 <= unc.data_confidence_pct <= 100.0
    assert 0.0 <= unc.ci_95_low <= unc.vsurs_point_estimate <= unc.ci_95_high <= 100.0

    s5p = synthetic_haveli_data["s5p"].copy()
    s5p["qa_value"] = [0.90] * 40 + [0.40] * 5
    s5p["cloud_fraction"] = [0.10] * 40 + [0.60] * 5
    filtered = filter_s5p_qa(s5p, min_qa_value=0.75, max_cloud_fraction=0.20)
    assert len(filtered) == 40

    qa_models = compare_calibration_models(s5p, synthetic_haveli_data["openaq"])
    assert len(qa_models) == 2

    did = compute_spatial_did(generate_synthetic_did_panel(n_pairs=12, seed=42))
    assert did.did_estimate < -0.04
    assert did.significant_at_05 is True

    summary = run_benchmark_suite(output_dir=tmp_path)
    for fig_path in summary["artifacts"]["figures"]:
        p = tmp_path / "figures" / fig_path.split("/")[-1].split("\\")[-1]
        assert p.exists()
        with Image.open(p) as im:
            assert im.format == "PNG"
    for tex_path in summary["artifacts"]["tables"].values():
        tp = tmp_path / "tables" / tex_path.split("/")[-1].split("\\")[-1]
        assert tp.exists() and "\\begin{tabular}" in tp.read_text(encoding="utf-8")
