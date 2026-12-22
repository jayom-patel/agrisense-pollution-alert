"""Hourly meteorology client using Open-Meteo (primary) & NASA POWER (secondary) + synthetic fallback."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import requests

from src.config import HAVELI_CENTER


def _generate_synthetic_hourly_meteo(
    hours: int = 48,
    start_utc: Optional[datetime] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate deterministic, realistic Haveli/Pune diurnal hourly meteorology."""
    rng = np.random.default_rng(seed)
    base = (start_utc or datetime.now(timezone.utc)).replace(minute=0, second=0, microsecond=0)
    # Shift to IST (+05:30) for realistic diurnal solar cycle
    timestamps = [base + timedelta(hours=h) for h in range(hours)]
    ist_hours = np.array([((ts + timedelta(hours=5, minutes=30)).hour) for ts in timestamps], dtype=float)

    # Temperature peaks ~14:30 IST, trough ~05:30 IST
    temp_c = 26.5 + 7.5 * np.sin(2 * np.pi * (ist_hours - 8.5) / 24.0) + rng.normal(0.0, 0.4, size=hours)
    rh_pct = np.clip(62.0 - 24.0 * np.sin(2 * np.pi * (ist_hours - 8.5) / 24.0) + rng.normal(0.0, 2.0, size=hours), 22.0, 95.0)

    # Boundary layer height: shallow night inversion (~220m), afternoon convective mixing (~1550m)
    day_factor = np.clip(np.sin(np.pi * np.clip(ist_hours - 6.5, 0.0, 12.0) / 12.0), 0.0, 1.0)
    pblh_m = 210.0 + 1350.0 * day_factor

    # Afternoon westerly/northwesterly breeze (~285 deg = from WNW, pushing Pune/Bhosari plumes into Haveli)
    wind_speed_ms = np.clip(1.6 + 2.8 * day_factor + rng.normal(0.0, 0.25, size=hours), 0.6, 8.5)
    wind_dir_deg = (285.0 + 20.0 * np.sin(2 * np.pi * np.arange(hours) / 24.0) + rng.normal(0.0, 5.0, size=hours)) % 360.0

    return pd.DataFrame(
        {
            "timestamp_utc": [ts.strftime("%Y-%m-%dT%H:%M:%SZ") for ts in timestamps],
            "ist_hour": ist_hours.astype(int),
            "temperature_c": np.round(temp_c, 2),
            "relative_humidity_pct": np.round(rh_pct, 1),
            "wind_speed_ms": np.round(wind_speed_ms, 2),
            "wind_dir_deg": np.round(wind_dir_deg, 1),
            "pblh_m": np.round(pblh_m, 1),
            "precipitation_mm": np.zeros(hours, dtype=float),
            "provenance": "synthetic",
        }
    )


def fetch_hourly_meteorology(
    lat: float = HAVELI_CENTER[0],
    lon: float = HAVELI_CENTER[1],
    forecast_hours: int = 48,
    prefer_live: bool = False,
) -> Tuple[pd.DataFrame, str]:
    """Fetch hourly wind speed, wind direction, PBLH, temperature, and RH.

    Tries Open-Meteo first, then NASA POWER, then deterministic synthetic diurnal cycle.
    """
    if prefer_live:
        # 1. Open-Meteo API (keyless, fast)
        try:
            resp = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": round(lat, 4),
                    "longitude": round(lon, 4),
                    "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,boundary_layer_height,precipitation",
                    "wind_speed_unit": "ms",
                    "forecast_days": max(2, int(np.ceil(forecast_hours / 24.0))),
                    "timezone": "UTC",
                },
                timeout=8,
            )
            if resp.status_code == 200:
                hourly = resp.json().get("hourly", {})
                times = hourly.get("time", [])
                if times:
                    df = pd.DataFrame(
                        {
                            "timestamp_utc": [f"{t}:00Z" if len(t) == 16 else t for t in times[:forecast_hours]],
                            "temperature_c": hourly["temperature_2m"][:forecast_hours],
                            "relative_humidity_pct": hourly["relative_humidity_2m"][:forecast_hours],
                            "wind_speed_ms": hourly["wind_speed_10m"][:forecast_hours],
                            "wind_dir_deg": hourly["wind_direction_10m"][:forecast_hours],
                            "pblh_m": hourly.get("boundary_layer_height", [800.0] * len(times))[:forecast_hours],
                            "precipitation_mm": hourly.get("precipitation", [0.0] * len(times))[:forecast_hours],
                        }
                    )
                    df["ist_hour"] = (
                        pd.to_datetime(df["timestamp_utc"], utc=True) + pd.Timedelta(hours=5, minutes=30)
                    ).dt.hour
                    df["pblh_m"] = pd.to_numeric(df["pblh_m"], errors="coerce").fillna(650.0)
                    df["provenance"] = "live_open_meteo"
                    return df.reset_index(drop=True), "live"
        except Exception:
            pass

        # 2. NASA POWER API fallback (recent hourly archive)
        try:
            end_dt = datetime.now(timezone.utc).date()
            start_dt = end_dt - timedelta(days=2)
            resp = requests.get(
                "https://power.larc.nasa.gov/api/temporal/hourly/point",
                params={
                    "parameters": "T2M,RH2M,WS10M,WD10M",
                    "community": "AG",
                    "longitude": round(lon, 4),
                    "latitude": round(lat, 4),
                    "start": start_dt.strftime("%Y%m%d"),
                    "end": end_dt.strftime("%Y%m%d"),
                    "format": "JSON",
                },
                timeout=10,
            )
            if resp.status_code == 200:
                param = resp.json().get("properties", {}).get("parameter", {})
                t2m = param.get("T2M", {})
                keys = sorted(t2m.keys())[-forecast_hours:]
                if keys:
                    rows = []
                    for k in keys:
                        dt = datetime.strptime(k, "%Y%m%d%H").replace(tzinfo=timezone.utc)
                        ist_h = (dt + timedelta(hours=5, minutes=30)).hour
                        day_f = max(0.0, np.sin(np.pi * min(max(ist_h - 6.5, 0.0), 12.0) / 12.0))
                        rows.append(
                            {
                                "timestamp_utc": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                "ist_hour": ist_h,
                                "temperature_c": float(param["T2M"].get(k, 26.0)),
                                "relative_humidity_pct": float(param["RH2M"].get(k, 55.0)),
                                "wind_speed_ms": float(param["WS10M"].get(k, 2.5)),
                                "wind_dir_deg": float(param["WD10M"].get(k, 270.0)),
                                "pblh_m": round(250.0 + 1200.0 * day_f, 1),
                                "precipitation_mm": 0.0,
                                "provenance": "live_nasa_power",
                            }
                        )
                    return pd.DataFrame(rows), "live"
        except Exception:
            pass

    return _generate_synthetic_hourly_meteo(hours=forecast_hours), "synthetic"
