"""Root CLI entrypoint generating haveli_pollution_report.html & Module E PDF/JSON certificates."""

from __future__ import annotations

import argparse

from agrisense.dss.paow import optimize_operation_windows
from agrisense.fusion.pw_cpsi import compute_pw_cpsi
from agrisense.i18n.verifier import build_action_plan_facts, verify_and_render_advisory
from agrisense.ingest.landcover_gate import check_plot_availability_and_landcover
from agrisense.ingest.plot_zones import compute_plot_zones
from src.advisory.action_advisor import generate_agronomic_advisory
from src.advisory.translator import render_farmer_advisory
from src.config import HAVELI_PARCEL_PRESETS, ROOT_DIR, bbox_center, bbox_to_geojson_polygon, get_settings
from src.ingestion.csv_compat import ensure_haveli_seed_csvs
from src.ingestion.gee_sentinel import (
    fetch_sentinel2_series,
    fetch_sentinel5p_series,
    fetch_upwind_hotspots_and_fires,
)
from src.ingestion.meteo_client import fetch_hourly_meteorology
from src.ingestion.openaq_client import fetch_openaq_ground_proxy
from src.models.calibration import calibrate_satellite_to_ground
from src.models.plume_forecaster import forecast_plume_intersection
from src.models.stomatal_risk_engine import compute_vsurs, score_daily_vsurs_series
from src.models.stress_disentangler import disentangle_crop_stress
from src.reporting.evidence_ledger import (
    build_exposure_certificate_payload,
    write_exposure_certificate_files,
)
from src.reporting.html_report import write_haveli_html_report


def run_pipeline(
    preset_name: str = "Uruli Kanchan — Grapes & Pomegranate",
    prefer_live: bool = False,
    lang: str = "en",
) -> dict:
    """Execute end-to-end AgriSense / AgriGuard-VS pipeline and write HTML, PDF, and JSON outputs."""
    settings = get_settings()
    ensure_haveli_seed_csvs(settings.data_dir)

    preset = HAVELI_PARCEL_PRESETS.get(
        preset_name, next(iter(HAVELI_PARCEL_PRESETS.values()))
    )
    geojson_poly = bbox_to_geojson_polygon(preset.bbox)
    lat, lon = bbox_center(preset.bbox)

    gate = check_plot_availability_and_landcover(geojson_poly, prefer_live=prefer_live)
    zones = compute_plot_zones(
        geojson_poly,
        window_days=30,
        prefer_live=prefer_live,
        output_json_path=settings.data_dir / "plot_zones.json",
    )

    s5p_df, s5p_prov = fetch_sentinel5p_series(
        preset.bbox, prefer_live=prefer_live, data_dir=settings.data_dir, geojson=geojson_poly
    )
    s2_df, s2_prov = fetch_sentinel2_series(
        preset.bbox, prefer_live=prefer_live, data_dir=settings.data_dir, geojson=geojson_poly
    )
    openaq_df, oaq_prov = fetch_openaq_ground_proxy((lat, lon), prefer_live=prefer_live, data_dir=settings.data_dir)
    meteo_df, met_prov = fetch_hourly_meteorology(lat, lon, forecast_hours=48, prefer_live=prefer_live)
    hotspots, hs_prov = fetch_upwind_hotspots_and_fires(preset.bbox, prefer_live=prefer_live)

    calibration = calibrate_satellite_to_ground(s5p_df, openaq_df)
    plume = forecast_plume_intersection(preset.bbox, hotspots=hotspots, meteo_df=meteo_df, horizon_hours=24)

    latest_s5p = s5p_df.iloc[-1]
    daytime_met = meteo_df[meteo_df["ist_hour"].between(9, 15)]
    met_row = daytime_met.iloc[0] if not daytime_met.empty else meteo_df.iloc[0]

    latest_vsurs = compute_vsurs(
        no2_mol_m2=float(latest_s5p["no2_mol_m2"]),
        so2_mol_m2=float(latest_s5p["so2_mol_m2"]),
        o3_mol_m2=float(latest_s5p["o3_mol_m2"]),
        aer_ai=float(latest_s5p["aer_ai"]),
        temp_c=float(met_row["temperature_c"]),
        relative_humidity_pct=float(met_row["relative_humidity_pct"]),
        ist_hour=int(met_row["ist_hour"]),
        crop=preset.default_crop,
        growth_stage=preset.default_stage,
    )
    vsurs_daily = score_daily_vsurs_series(
        s5p_df,
        crop=preset.default_crop,
        growth_stage=preset.default_stage,
    )
    cpsi = compute_pw_cpsi(
        s5p_df,
        crop=preset.default_crop,
        growth_stage=preset.default_stage,
        raw_provenance=s5p_prov,
    )
    paow = optimize_operation_windows(
        meteo_df,
        plume.hourly_risk_df,
        crop=preset.default_crop,
        growth_stage=preset.default_stage,
        aer_ai=float(latest_s5p["aer_ai"]),
    )
    stress = disentangle_crop_stress(s2_df, vsurs_daily, pollution_col="vsurs_score")
    advisory = generate_agronomic_advisory(
        latest_vsurs,
        plume,
        meteo_df,
        so2_mol_m2=float(latest_s5p["so2_mol_m2"]),
        no2_mol_m2=float(latest_s5p["no2_mol_m2"]),
    )
    facts = build_action_plan_facts(
        advisory, paow, cpsi, is_data_unknown_or_stale=(s5p_prov in {"missing", "synthetic"})
    )
    verified = verify_and_render_advisory(facts, lang=lang)
    advisory_text = render_farmer_advisory(advisory, latest_vsurs, plume, lang=lang)

    cert = build_exposure_certificate_payload(
        parcel_name=preset.name,
        village=preset.village,
        bbox=preset.bbox,
        area_ha=preset.area_ha,
        crop=preset.default_crop,
        growth_stage=preset.default_stage,
        s5p_df=s5p_df,
        s2_df=s2_df,
        vsurs_series_df=vsurs_daily,
        latest_vsurs=latest_vsurs,
        calibration=calibration,
        plume=plume,
        stress=stress,
    )

    json_path, pdf_path = write_exposure_certificate_files(cert, settings.data_dir)
    html_path = write_haveli_html_report(
        ROOT_DIR / "haveli_pollution_report.html",
        parcel_name=preset.name,
        vsurs=latest_vsurs,
        plume=plume,
        stress=stress,
        calibration=calibration,
        advisory=advisory,
        certificate=cert,
        cpsi=cpsi,
        paow=paow,
        gate=gate,
        zones=zones,
        tts_speech_text=verified.final_text,
        lang=lang,
    )

    return {
        "html_report": str(html_path),
        "certificate_json": str(json_path),
        "certificate_pdf": str(pdf_path),
        "sha256": cert["verification"]["payload_sha256"],
        "provenance": {"s5p": s5p_prov, "s2": s2_prov, "openaq": oaq_prov, "meteo": met_prov, "hotspots": hs_prov},
        "advisory_text": advisory_text,
        "verified_advisory": verified.final_text,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate AgriSense / AgriGuard-VS Haveli reports & exposure ledger.")
    parser.add_argument("--parcel", default="Uruli Kanchan — Grapes & Pomegranate", help="Preset parcel name")
    parser.add_argument("--live", action="store_true", help="Attempt live GEE/OpenAQ/Open-Meteo queries")
    parser.add_argument("--lang", default="en", choices=["en", "mr", "hi"], help="Advisory language")
    args = parser.parse_args()

    result = run_pipeline(preset_name=args.parcel, prefer_live=args.live, lang=args.lang)
    print(f"HTML Report      : {result['html_report']}")
    print(f"Certificate JSON : {result['certificate_json']}")
    print(f"Certificate PDF  : {result['certificate_pdf']}")
    print(f"SHA-256 Digest   : {result['sha256']}")
    print("\n--- Verified Action Plan ---\n" + result["verified_advisory"])


if __name__ == "__main__":
    main()
