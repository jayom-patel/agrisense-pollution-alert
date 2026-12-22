"""Tests for Module A: 2D Lagrangian/Gaussian Plume Forecaster."""

from __future__ import annotations

import pandas as pd

from src.ingestion.gee_sentinel import HotspotPoint
from src.models.plume_forecaster import forecast_plume_intersection


def _constant_meteo(wind_speed_ms: float, wind_dir_deg: float, hours: int = 24) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp_utc": [f"2026-12-04T{h:02d}:00:00Z" for h in range(hours)],
            "wind_speed_ms": [wind_speed_ms] * hours,
            "wind_dir_deg": [wind_dir_deg] * hours,
            "pblh_m": [450.0] * hours,
        }
    )


def test_upwind_plume_intersects_within_6_to_24h(sample_parcel):
    # Parcel centered around ~18.475N, 74.065E. Place industrial source ~22 km due West;
    # wind FROM West (270 deg) at 2.0 m/s (~7.2 km/h) hits around ~3-4h; at 1.0 m/s (~3.6 km/h) hits ~6-8h.
    upwind_source = HotspotPoint(
        source_id="IND-WEST",
        name="West Industrial Zone",
        lat=18.475,
        lon=73.840,  # ~23.7 km west
        source_type="Industrial/Urban Drift",
        intensity=1.4,
        provenance="synthetic",
        detected_at="2026-12-04T00:00:00Z",
    )
    meteo = _constant_meteo(wind_speed_ms=1.0, wind_dir_deg=270.0, hours=24)
    res = forecast_plume_intersection(sample_parcel.bbox, hotspots=[upwind_source], meteo_df=meteo, horizon_hours=24)

    assert res.intersection_probability > 0.65
    assert res.source_attribution_tag == "Industrial/Urban Drift"
    assert res.arrival_window_hours is not None
    assert 4 <= res.arrival_window_hours[0] <= 12
    assert res.peak_eta_hours is not None


def test_downwind_source_misses_parcel(sample_parcel):
    # Source is East of parcel while wind blows FROM West (270 deg) -> blows away from farm
    downwind_source = HotspotPoint(
        source_id="FIRE-EAST",
        name="East Fire",
        lat=18.475,
        lon=74.250,
        source_type="Biomass/Stubble Burning",
        intensity=1.4,
        provenance="synthetic",
        detected_at="2026-12-04T00:00:00Z",
    )
    meteo = _constant_meteo(wind_speed_ms=2.5, wind_dir_deg=270.0, hours=24)
    res = forecast_plume_intersection(sample_parcel.bbox, hotspots=[downwind_source], meteo_df=meteo, horizon_hours=24)

    assert res.intersection_probability < 0.25
    assert res.source_attribution_tag == "Low / Background Drift"
