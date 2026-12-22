"""FastAPI JSON service for mobile, WhatsApp, and IVR clients."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import FastAPI
from pydantic import BaseModel, Field

from agrisense.dss.paow import optimize_operation_windows
from agrisense.fusion.pw_cpsi import compute_pw_cpsi
from agrisense.i18n.verifier import build_action_plan_facts, verify_and_render_advisory
from agrisense.ingest.geometry import parse_plot_geometry
from agrisense.ingest.landcover_gate import check_plot_availability_and_landcover
from agrisense.ingest.plot_zones import compute_plot_zones
from agrisense.provenance import map_source_to_provenance
from agrisense.rules_loader import get_crop_rules, get_threshold_rules
from src.advisory.action_advisor import generate_agronomic_advisory
from src.advisory.disaster_alerts import detect_upcoming_disasters
from src.config import get_settings
from src.ingestion.gee_sentinel import (
    fetch_sentinel2_series,
    fetch_sentinel5p_series,
    fetch_upwind_hotspots_and_fires,
)
from src.ingestion.meteo_client import fetch_hourly_meteorology
from src.models.plume_forecaster import forecast_plume_intersection
from src.models.stomatal_risk_engine import compute_vsurs


app = FastAPI(title="AgriSense DSS API", version="2.1.0")


class PlanRequest(BaseModel):
    geojson: Dict[str, Any] = Field(..., description="GeoJSON Polygon or Feature")
    crop: str = "Tomato"
    growth_stage: str = "Flowering/Pollination"
    language: str = "mr"
    rainfast_class: str = "standard_4h"
    prefer_live: bool = False


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": "agrisense-api"}


@app.get("/v1/rules")
def list_rules() -> Dict[str, Any]:
    return {
        "crops": get_crop_rules(),
        "thresholds": get_threshold_rules(),
    }


@app.post("/v1/plan")
def generate_plot_plan(req: PlanRequest) -> Dict[str, Any]:
    settings = get_settings()
    plot = parse_plot_geometry(req.geojson)

    gate = check_plot_availability_and_landcover(plot.geojson, prefer_live=req.prefer_live)
    zones = compute_plot_zones(plot.geojson, window_days=30, prefer_live=req.prefer_live)

    s5p_df, s5p_prov = fetch_sentinel5p_series(
        plot.bbox, days=45, prefer_live=req.prefer_live, data_dir=settings.data_dir, geojson=plot.geojson
    )
    _, s2_prov = fetch_sentinel2_series(
        plot.bbox, days=45, prefer_live=req.prefer_live, data_dir=settings.data_dir, geojson=plot.geojson
    )
    meteo_df, met_prov = fetch_hourly_meteorology(
        plot.centroid_lat, plot.centroid_lon, forecast_hours=48, prefer_live=req.prefer_live
    )
    hotspots, _ = fetch_upwind_hotspots_and_fires(plot.bbox, prefer_live=req.prefer_live)

    plume = forecast_plume_intersection(plot.bbox, hotspots=hotspots, meteo_df=meteo_df, horizon_hours=24)
    latest_s5p = s5p_df.iloc[-1]
    met_row = meteo_df.iloc[0]

    vsurs = compute_vsurs(
        no2_mol_m2=float(latest_s5p["no2_mol_m2"]),
        so2_mol_m2=float(latest_s5p["so2_mol_m2"]),
        o3_mol_m2=float(latest_s5p["o3_mol_m2"]),
        aer_ai=float(latest_s5p["aer_ai"]),
        temp_c=float(met_row["temperature_c"]),
        relative_humidity_pct=float(met_row["relative_humidity_pct"]),
        ist_hour=int(met_row.get("ist_hour", 11)),
        crop=req.crop,
        growth_stage=req.growth_stage,
    )
    cpsi = compute_pw_cpsi(s5p_df, crop=req.crop, growth_stage=req.growth_stage, raw_provenance=s5p_prov)
    paow = optimize_operation_windows(
        meteo_df, plume.hourly_risk_df, crop=req.crop, growth_stage=req.growth_stage,
        rainfast_class=req.rainfast_class, aer_ai=float(latest_s5p["aer_ai"]),
    )
    advisory = generate_agronomic_advisory(
        vsurs, plume, meteo_df,
        so2_mol_m2=float(latest_s5p["so2_mol_m2"]),
        no2_mol_m2=float(latest_s5p["no2_mol_m2"]),
    )
    disasters = detect_upcoming_disasters(plume, vsurs, advisory, meteo_df, aer_ai=float(latest_s5p["aer_ai"]))
    facts = build_action_plan_facts(
        advisory, paow, cpsi, is_data_unknown_or_stale=(s5p_prov in {"missing", "synthetic"})
    )
    verified = verify_and_render_advisory(facts, lang=req.language)

    return {
        "plot": {
            "area_ha": plot.area_ha,
            "centroid": [plot.centroid_lat, plot.centroid_lon],
            "is_irregular_polygon": plot.is_irregular_polygon,
        },
        "landcover_gate": gate.to_dict(),
        "plot_zones": zones.to_dict(),
        "pw_cpsi": cpsi.to_dict(),
        "paow": paow.to_dict(),
        "upcoming_disasters": [d.to_dict() for d in disasters],
        "verified_advisory": verified.to_dict(),
        "provenance": {
            "s5p": map_source_to_provenance(s5p_prov).to_dict(),
            "s2": map_source_to_provenance(s2_prov).to_dict(),
            "weather": map_source_to_provenance(met_prov).to_dict(),
        },
    }
