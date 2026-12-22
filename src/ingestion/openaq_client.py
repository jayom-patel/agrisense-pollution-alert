"""OpenAQ v3 regional ground-station proxy client (25 km radius around Pune/Haveli)."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests

from agrisense.ingest.resilience import get_logger, normalize_aq_unit, retry_with_backoff
from src.config import HAVELI_CENTER, OPENAQ_PROXY_RADIUS_KM, get_settings
from src.ingestion.csv_compat import generate_synthetic_haveli_datasets, read_haveli_csv, write_haveli_csv

LOGGER = get_logger("agrisense.ingest.openaq")


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def fetch_openaq_ground_proxy(
    center: Tuple[float, float] = HAVELI_CENTER,
    radius_km: float = OPENAQ_PROXY_RADIUS_KM,
    days: int = 45,
    prefer_live: bool = False,
    data_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, str]:
    """Fetch OpenAQ v3 regional measurements (ug/m^3) within radius_km of Haveli/Pune.

    Falls back to cached CSV or deterministic synthetic telemetry when offline or unconfigured.
    """
    settings = get_settings()
    target_dir = data_dir or settings.data_dir
    cache_path = target_dir / "haveli_openaq_ground.csv"

    if prefer_live and settings.openaq_api_key:
        try:
            headers = {"X-API-Key": settings.openaq_api_key, "Accept": "application/json"}
            lat, lon = center
            radius_m = int(min(25000, max(1000, radius_km * 1000)))
            loc_resp = retry_with_backoff(
                lambda: requests.get(
                    "https://api.openaq.org/v3/locations",
                    params={"coordinates": f"{lat:.4f},{lon:.4f}", "radius": radius_m, "limit": 10},
                    headers=headers,
                    timeout=8,
                ),
                retries=2,
                logger=LOGGER,
            )
            if loc_resp.status_code == 200:
                locations = loc_resp.json().get("results", [])
                sensor_records: List[Dict[str, object]] = []
                date_from = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT00:00:00Z")

                for loc in locations[:3]:
                    loc_name = loc.get("name", "Pune OpenAQ Station")
                    coords = loc.get("coordinates") or {}
                    dist_km = _haversine_km(
                        lat,
                        lon,
                        float(coords.get("latitude", lat)),
                        float(coords.get("longitude", lon)),
                    )
                    for sensor in loc.get("sensors", []):
                        param_obj = sensor.get("parameter") or {}
                        param_name = param_obj.get("name", "").lower()
                        param_unit = param_obj.get("units", "ug/m3")
                        if param_name not in {"no2", "pm25"}:
                            continue
                        sensor_id = sensor.get("id")
                        m_resp = retry_with_backoff(
                            lambda sid=sensor_id: requests.get(
                                f"https://api.openaq.org/v3/sensors/{sid}/days",
                                params={"datetime_from": date_from, "limit": days},
                                headers=headers,
                                timeout=8,
                            ),
                            retries=2,
                            logger=LOGGER,
                        )
                        if m_resp.status_code != 200:
                            continue
                        for item in m_resp.json().get("results", []):
                            period = item.get("period") or {}
                            dt_from = (period.get("datetimeFrom") or {}).get("utc", "")[:10]
                            val = item.get("value")
                            if dt_from and val is not None:
                                norm_val, _ = normalize_aq_unit(float(val), str(param_unit), param_name)
                                sensor_records.append(
                                    {
                                        "date": dt_from,
                                        "station_name": loc_name,
                                        "distance_km": round(dist_km, 2),
                                        "parameter": param_name,
                                        "value": round(norm_val, 3),
                                    }
                                )

                if sensor_records:
                    raw_df = pd.DataFrame(sensor_records)
                    pivoted = (
                        raw_df.pivot_table(
                            index=["date", "station_name", "distance_km"],
                            columns="parameter",
                            values="value",
                            aggfunc="mean",
                        )
                        .reset_index()
                    )
                    pivoted = pivoted.rename(columns={"no2": "no2_ug_m3", "pm25": "pm25_ug_m3"})
                    for col in ("no2_ug_m3", "pm25_ug_m3"):
                        if col not in pivoted.columns:
                            pivoted[col] = float("nan")
                    pivoted = pivoted.groupby("date", as_index=False).agg(
                        {
                            "station_name": "first",
                            "distance_km": "min",
                            "no2_ug_m3": "mean",
                            "pm25_ug_m3": "mean",
                        }
                    )
                    pivoted["provenance"] = "live"
                    pivoted = pivoted.sort_values("date").ffill().bfill().reset_index(drop=True)
                    write_haveli_csv(pivoted, cache_path)
                    return pivoted, "live"
        except Exception:
            pass

    synthetic_openaq = generate_synthetic_haveli_datasets(days=days)["openaq"]
    df, prov = read_haveli_csv(cache_path, kind="openaq", fallback_df=synthetic_openaq)
    if "distance_km" not in df.columns:
        df["distance_km"] = 16.4
    if "station_name" not in df.columns:
        df["station_name"] = "Pune Regional Proxy"
    if "provenance" not in df.columns:
        df["provenance"] = prov
    return df, prov
