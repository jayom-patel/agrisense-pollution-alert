"""Tests for Module E: SHA-256 Tamper-Evident Exposure Certificate & CLI Report Generation."""

from __future__ import annotations

import copy
from pathlib import Path

from generate_report import run_pipeline
from src.models.calibration import calibrate_satellite_to_ground
from src.models.plume_forecaster import forecast_plume_intersection
from src.models.stomatal_risk_engine import compute_vsurs, score_daily_vsurs_series
from src.models.stress_disentangler import disentangle_crop_stress
from src.reporting.evidence_ledger import (
    build_exposure_certificate_payload,
    verify_exposure_certificate,
    write_exposure_certificate_files,
)


def test_certificate_sha256_integrity_and_tamper_detection(
    tmp_path,
    sample_parcel,
    synthetic_haveli_data,
    synthetic_meteo_48h,
    sample_hotspots,
):
    s5p_df = synthetic_haveli_data["s5p"]
    s2_df = synthetic_haveli_data["s2"]
    openaq_df = synthetic_haveli_data["openaq"]

    cal = calibrate_satellite_to_ground(s5p_df, openaq_df)
    plume = forecast_plume_intersection(sample_parcel.bbox, hotspots=sample_hotspots, meteo_df=synthetic_meteo_48h)
    vsurs_daily = score_daily_vsurs_series(s5p_df, crop=sample_parcel.default_crop, growth_stage=sample_parcel.default_stage)
    latest_vsurs = compute_vsurs(
        no2_mol_m2=float(s5p_df.iloc[-1]["no2_mol_m2"]),
        so2_mol_m2=float(s5p_df.iloc[-1]["so2_mol_m2"]),
        o3_mol_m2=float(s5p_df.iloc[-1]["o3_mol_m2"]),
        aer_ai=float(s5p_df.iloc[-1]["aer_ai"]),
        temp_c=27.0,
        relative_humidity_pct=52.0,
        crop=sample_parcel.default_crop,
        growth_stage=sample_parcel.default_stage,
    )
    stress = disentangle_crop_stress(s2_df, vsurs_daily)

    cert = build_exposure_certificate_payload(
        parcel_name=sample_parcel.name,
        village=sample_parcel.village,
        bbox=sample_parcel.bbox,
        area_ha=sample_parcel.area_ha,
        crop=sample_parcel.default_crop,
        growth_stage=sample_parcel.default_stage,
        s5p_df=s5p_df,
        s2_df=s2_df,
        vsurs_series_df=vsurs_daily,
        latest_vsurs=latest_vsurs,
        calibration=cal,
        plume=plume,
        stress=stress,
    )

    json_path, pdf_path = write_exposure_certificate_files(cert, tmp_path)
    assert json_path.exists()
    assert pdf_path.exists()
    assert pdf_path.read_bytes().startswith(b"%PDF-")

    ok, _ = verify_exposure_certificate(json_path)
    assert ok is True

    # Tampering with a single metric must fail SHA-256 verification
    tampered = copy.deepcopy(cert)
    tampered["exposure_summary"]["peak_vsurs_score"] = 99.99
    tamper_ok, msg = verify_exposure_certificate(tampered)
    assert tamper_ok is False
    assert "Tamper" in msg


def test_generate_report_cli_pipeline_end_to_end():
    out = run_pipeline(prefer_live=False, lang="en")
    assert Path(out["html_report"]).exists()
    assert Path(out["certificate_json"]).exists()
    assert Path(out["certificate_pdf"]).exists()
    assert len(out["sha256"]) == 64
