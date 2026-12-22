"""CLI tool to format and send the current AgriGuard-VS farm alert via WhatsApp."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.advisory.action_advisor import generate_agronomic_advisory
from src.advisory.disaster_alerts import detect_upcoming_disasters, format_disaster_sms
from src.advisory.whatsapp_sender import send_whatsapp_message
from src.config import HAVELI_PARCEL_PRESETS, bbox_center, get_settings
from src.ingestion.csv_compat import ensure_haveli_seed_csvs
from src.ingestion.gee_sentinel import fetch_sentinel5p_series, fetch_upwind_hotspots_and_fires
from src.ingestion.meteo_client import fetch_hourly_meteorology
from src.models.plume_forecaster import forecast_plume_intersection
from src.models.stomatal_risk_engine import compute_vsurs


def main() -> None:
    parser = argparse.ArgumentParser(description="Send AgriGuard-VS farm alert on WhatsApp.")
    parser.add_argument("--to", required=True, help="Farmer mobile number (e.g. +919876543210 or 9876543210)")
    parser.add_argument("--parcel", default="Uruli Kanchan — Grapes & Pomegranate", help="Preset parcel name")
    parser.add_argument("--lang", default="mr", choices=["en", "mr", "hi"], help="Alert language")
    parser.add_argument("--provider", default="auto", choices=["auto", "twilio", "whatsapp_cloud", "dry_run"])
    parser.add_argument("--live", action="store_true", help="Attempt live satellite/weather APIs")
    args = parser.parse_args()

    settings = get_settings()
    ensure_haveli_seed_csvs(settings.data_dir)
    preset = HAVELI_PARCEL_PRESETS.get(args.parcel, next(iter(HAVELI_PARCEL_PRESETS.values())))
    lat, lon = bbox_center(preset.bbox)

    s5p_df, _ = fetch_sentinel5p_series(preset.bbox, prefer_live=args.live, data_dir=settings.data_dir)
    meteo_df, _ = fetch_hourly_meteorology(lat, lon, forecast_hours=48, prefer_live=args.live)
    hotspots, _ = fetch_upwind_hotspots_and_fires(preset.bbox, prefer_live=args.live)

    plume = forecast_plume_intersection(preset.bbox, hotspots=hotspots, meteo_df=meteo_df, horizon_hours=24)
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
        crop=preset.default_crop,
        growth_stage=preset.default_stage,
    )
    advisory = generate_agronomic_advisory(
        vsurs, plume, meteo_df,
        so2_mol_m2=float(latest_s5p["so2_mol_m2"]),
        no2_mol_m2=float(latest_s5p["no2_mol_m2"]),
    )
    alerts = detect_upcoming_disasters(plume, vsurs, advisory, meteo_df, aer_ai=float(latest_s5p["aer_ai"]))
    msg = format_disaster_sms(alerts, crop=preset.default_crop, parcel_name=preset.name, lang=args.lang)

    res = send_whatsapp_message(recipient=args.to, message=msg, provider=args.provider)
    print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
