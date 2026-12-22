"""Module A: Wind-Driven 2D Lagrangian/Gaussian Plume Attribution & 6-24h Lead-Time Forecaster."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import HAVELI_BBOX, PLUME_BUFFER_RADIUS_KM, bbox_center
from src.ingestion.gee_sentinel import HotspotPoint


@dataclass(frozen=True)
class PlumeContribution:
    source_id: str
    source_name: str
    source_type: str
    distance_km: float
    peak_impact: float
    peak_eta_hours: int
    min_miss_km: float
    trajectory_points: List[Tuple[float, float]]


@dataclass(frozen=True)
class PlumeForecastResult:
    intersection_probability: float
    source_attribution_tag: str
    arrival_window_hours: Optional[Tuple[int, int]]
    peak_eta_hours: Optional[int]
    confidence_score: float
    dominant_source_name: str
    peak_relative_dose: float
    hourly_risk_df: pd.DataFrame
    contributions: List[PlumeContribution]
    summary: str

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["hourly_risk_df"] = self.hourly_risk_df.to_dict(orient="records")
        return data


def _latlon_to_meters(lat: float, lon: float, ref_lat: float, ref_lon: float) -> Tuple[float, float]:
    """Local equirectangular tangent projection in meters (x_east, y_north)."""
    lat_scale = 111320.0
    lon_scale = 111320.0 * math.cos(math.radians(ref_lat))
    return ((lon - ref_lon) * lon_scale, (lat - ref_lat) * lat_scale)


def _meters_to_latlon(x_m: float, y_m: float, ref_lat: float, ref_lon: float) -> Tuple[float, float]:
    lat_scale = 111320.0
    lon_scale = 111320.0 * max(0.2, math.cos(math.radians(ref_lat)))
    return (ref_lat + y_m / lat_scale, ref_lon + x_m / lon_scale)


def _wind_to_velocity(speed_ms: float, dir_from_deg: float) -> Tuple[float, float]:
    """Convert meteorological wind (speed m/s, direction FROM deg) to advection vector (vx, vy)."""
    rad = math.radians(dir_from_deg)
    vx = -speed_ms * math.sin(rad)
    vy = -speed_ms * math.cos(rad)
    return (vx, vy)


def _distance_to_box_m(
    px_m: float,
    py_m: float,
    half_width_m: float,
    half_height_m: float,
) -> float:
    dx = max(0.0, abs(px_m) - half_width_m)
    dy = max(0.0, abs(py_m) - half_height_m)
    return math.hypot(dx, dy)


def forecast_plume_intersection(
    farm_bbox: Tuple[float, float, float, float] = HAVELI_BBOX,
    hotspots: Sequence[HotspotPoint] = (),
    meteo_df: Optional[pd.DataFrame] = None,
    horizon_hours: int = 24,
    buffer_km: float = PLUME_BUFFER_RADIUS_KM,
    impact_threshold: float = 0.25,
) -> PlumeForecastResult:
    """Propagate upwind emission hotspots over hourly wind vectors to forecast farm plume hits."""
    ref_lat, ref_lon = bbox_center(farm_bbox)
    min_lon, min_lat, max_lon, max_lat = farm_bbox
    half_w_m, half_h_m = _latlon_to_meters(max_lat, max_lon, ref_lat, ref_lon)
    half_w_m = max(abs(half_w_m), 500.0)
    half_h_m = max(abs(half_h_m), 500.0)

    horizon = max(6, min(int(horizon_hours), 48))
    if meteo_df is None or meteo_df.empty:
        wind_speeds = np.full(horizon, 2.8)
        wind_dirs = np.full(horizon, 285.0)
        pblh = np.full(horizon, 700.0)
        timestamps = [f"+{h + 1}h" for h in range(horizon)]
    else:
        sub = meteo_df.iloc[:horizon]
        wind_speeds = pd.to_numeric(sub["wind_speed_ms"], errors="coerce").fillna(2.5).to_numpy(dtype=float)
        wind_dirs = pd.to_numeric(sub["wind_dir_deg"], errors="coerce").fillna(280.0).to_numpy(dtype=float)
        pblh = pd.to_numeric(sub.get("pblh_m", pd.Series([700.0] * len(sub))), errors="coerce").fillna(700.0).to_numpy(dtype=float)
        timestamps = (
            sub["timestamp_utc"].astype(str).tolist()
            if "timestamp_utc" in sub.columns
            else [f"+{h + 1}h" for h in range(len(sub))]
        )
        horizon = len(wind_speeds)

    hourly_total = np.zeros(horizon, dtype=float)
    hourly_by_type: Dict[str, np.ndarray] = {
        "Industrial/Urban Drift": np.zeros(horizon, dtype=float),
        "Biomass/Stubble Burning": np.zeros(horizon, dtype=float),
        "Local Dust/Aerosol": np.zeros(horizon, dtype=float),
    }
    contributions: List[PlumeContribution] = []

    for hs in hotspots:
        x0, y0 = _latlon_to_meters(hs.lat, hs.lon, ref_lat, ref_lon)
        dist_km = math.hypot(x0, y0) / 1000.0
        if dist_km > buffer_km:
            continue

        px, py = x0, y0
        travel_m = 0.0
        traj: List[Tuple[float, float]] = [(hs.lat, hs.lon)]
        peak_impact = 0.0
        peak_eta = 1
        min_miss_m = float("inf")

        for h in range(horizon):
            vx, vy = _wind_to_velocity(float(wind_speeds[h]), float(wind_dirs[h]))
            step_x = vx * 3600.0
            step_y = vy * 3600.0
            px += step_x
            py += step_y
            travel_m += math.hypot(step_x, step_y)
            traj.append(_meters_to_latlon(px, py, ref_lat, ref_lon))

            d_box_m = _distance_to_box_m(px, py, half_w_m, half_h_m)
            min_miss_m = min(min_miss_m, d_box_m)

            # Rural-suburban Pasquill-Gifford lateral dispersion + PBLH vertical confinement
            sigma_y = max(450.0, 0.22 * travel_m / math.sqrt(1.0 + 0.0004 * travel_m))
            pbl_factor = float(np.clip(800.0 / max(float(pblh[h]), 160.0), 0.55, 2.2))
            decay = math.exp(-travel_m / 65000.0)
            impact = float(hs.intensity) * pbl_factor * decay * math.exp(-0.5 * (d_box_m / sigma_y) ** 2)

            hourly_total[h] += impact
            bucket = hs.source_type if hs.source_type in hourly_by_type else "Local Dust/Aerosol"
            hourly_by_type[bucket][h] += impact

            if impact > peak_impact:
                peak_impact = impact
                peak_eta = h + 1

        contributions.append(
            PlumeContribution(
                source_id=hs.source_id,
                source_name=hs.name,
                source_type=hs.source_type,
                distance_km=round(dist_km, 2),
                peak_impact=round(peak_impact, 4),
                peak_eta_hours=peak_eta,
                min_miss_km=round(min_miss_m / 1000.0, 2),
                trajectory_points=traj,
            )
        )

    contributions.sort(key=lambda c: c.peak_impact, reverse=True)
    peak_dose = float(np.max(hourly_total)) if len(hourly_total) else 0.0

    # Smooth logistic mapping from dimensionless relative plume dose to intersection probability [0, 1]
    intersection_prob = float(np.clip(1.0 / (1.0 + math.exp(-4.2 * (peak_dose - 0.35))), 0.0, 0.99))
    if peak_dose < 0.03:
        intersection_prob = round(peak_dose * 2.0, 3)

    hit_hours = [int(i + 1) for i, val in enumerate(hourly_total) if val >= impact_threshold]
    if hit_hours:
        arrival_window: Optional[Tuple[int, int]] = (min(hit_hours), max(hit_hours))
        peak_eta_overall: Optional[int] = int(np.argmax(hourly_total)) + 1
    elif peak_dose >= 0.10:
        peak_eta_overall = int(np.argmax(hourly_total)) + 1
        arrival_window = (max(1, peak_eta_overall - 1), min(horizon, peak_eta_overall + 1))
    else:
        arrival_window = None
        peak_eta_overall = None

    # Source attribution based on cumulative contribution across forecast window
    type_totals = {k: float(np.sum(v)) for k, v in hourly_by_type.items()}
    total_mass = sum(type_totals.values())
    if total_mass <= 0.08 or peak_dose < 0.10:
        attribution_tag = "Low / Background Drift"
        confidence = round(max(45.0, 85.0 - peak_dose * 100.0), 1)
        dominant_name = "None (Clear Upwind Fetch)"
    else:
        attribution_tag = max(type_totals, key=lambda k: type_totals[k])
        share = type_totals[attribution_tag] / max(total_mass, 1e-6)
        confidence = round(float(np.clip(45.0 + 35.0 * share + 20.0 * min(1.0, peak_dose), 35.0, 96.0)), 1)
        dominant_name = contributions[0].source_name if contributions else attribution_tag

    hourly_df = pd.DataFrame(
        {
            "lead_hour": np.arange(1, horizon + 1),
            "timestamp_utc": timestamps,
            "wind_speed_ms": np.round(wind_speeds, 2),
            "wind_dir_deg": np.round(wind_dirs, 1),
            "pblh_m": np.round(pblh, 1),
            "total_plume_load": np.round(hourly_total, 4),
            "industrial_load": np.round(hourly_by_type["Industrial/Urban Drift"], 4),
            "biomass_load": np.round(hourly_by_type["Biomass/Stubble Burning"], 4),
            "dust_load": np.round(hourly_by_type["Local Dust/Aerosol"], 4),
        }
    )

    if arrival_window and peak_eta_overall is not None:
        summary = (
            f"Predicted {attribution_tag} plume from {dominant_name} intersecting parcel between "
            f"+{arrival_window[0]}h and +{arrival_window[1]}h (peak at +{peak_eta_overall}h, "
            f"probability {intersection_prob * 100:.0f}%, confidence {confidence:.0f}%)."
        )
    else:
        summary = (
            f"No significant upwind plume intersection predicted over the next {horizon}h "
            f"(peak relative dose {peak_dose:.2f})."
        )

    return PlumeForecastResult(
        intersection_probability=round(intersection_prob, 3),
        source_attribution_tag=attribution_tag,
        arrival_window_hours=arrival_window,
        peak_eta_hours=peak_eta_overall,
        confidence_score=confidence,
        dominant_source_name=dominant_name,
        peak_relative_dose=round(peak_dose, 4),
        hourly_risk_df=hourly_df,
        contributions=contributions,
        summary=summary,
    )
