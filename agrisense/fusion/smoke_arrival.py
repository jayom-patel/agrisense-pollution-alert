"""F5: Plot-edge smoke arrival bearing, PM2.5 spike validation & alternatives-first residue guidance."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from agrisense.i18n.loader import load_locale
from src.config import HAVELI_BBOX, bbox_center
from src.ingestion.gee_sentinel import HotspotPoint
from src.models.plume_forecaster import PlumeForecastResult


COMPASS_8 = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


@dataclass(frozen=True)
class SmokeEdgeAlert:
    neighbour_fire_count: int
    nearest_fire_km: Optional[float]
    arrival_edge: str  # e.g., "NW edge" or "None"
    lead_time_hours: Optional[int]
    boundary_clearing_advice: str
    no_burn_alternatives_message: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Bearing in degrees clockwise from North from (lat1, lon1) to (lat2, lon2)."""
    dy = (lat2 - lat1) * 111320.0
    dx = (lon2 - lon1) * 111320.0 * max(0.2, math.cos(math.radians(lat1)))
    ang = math.degrees(math.atan2(dx, dy)) % 360.0
    return ang


def _deg_to_compass(deg: float) -> str:
    idx = int(((deg + 22.5) % 360.0) // 45.0)
    return COMPASS_8[idx]


def build_smoke_edge_alert(
    farm_bbox: Tuple[float, float, float, float] = HAVELI_BBOX,
    hotspots: Sequence[HotspotPoint] = (),
    plume: Optional[PlumeForecastResult] = None,
    lang: str = "en",
    neighbour_radius_km: float = 15.0,
) -> SmokeEdgeAlert:
    """Compute which plot edge smoke reaches first and enforce alternatives-first residue guidance."""
    c_lat, c_lon = bbox_center(farm_bbox)
    loc = load_locale(lang)

    fire_points = [h for h in hotspots if "Biomass" in h.source_type or "FIRMS" in h.source_id]
    nearby: List[Tuple[float, HotspotPoint]] = []
    for f in fire_points:
        dy_km = (f.lat - c_lat) * 111.32
        dx_km = (f.lon - c_lon) * 111.32 * max(0.2, math.cos(math.radians(c_lat)))
        dist_km = math.hypot(dx_km, dy_km)
        if dist_km <= neighbour_radius_km:
            nearby.append((dist_km, f))
    nearby.sort(key=lambda x: x[0])

    # Determine arrival edge from dominant fire/plume direction
    arrival_edge = "None"
    lead_h = plume.peak_eta_hours if plume else None
    if nearby:
        _, nearest_fire = nearby[0]
        brg = _bearing_deg(c_lat, c_lon, nearest_fire.lat, nearest_fire.lon)
        arrival_edge = f"{_deg_to_compass(brg)} edge"
    elif plume and plume.contributions:
        top = plume.contributions[0]
        src_pt = top.trajectory_points[0]
        brg = _bearing_deg(c_lat, c_lon, src_pt[0], src_pt[1])
        arrival_edge = f"{_deg_to_compass(brg)} edge"

    clearing_msg = (
        f"Inspect and protect the {arrival_edge} boundary first (clear dry bund trash away from crops; keep water mist/cover ready)."
        if arrival_edge != "None"
        else "No directional smoke-plume edge alert active."
    )

    return SmokeEdgeAlert(
        neighbour_fire_count=len(nearby),
        nearest_fire_km=round(nearby[0][0], 2) if nearby else None,
        arrival_edge=arrival_edge,
        lead_time_hours=lead_h,
        boundary_clearing_advice=clearing_msg,
        no_burn_alternatives_message=loc["action_no_burn_reminder"],
    )


def evaluate_smoke_alert_precision_recall(
    predicted_alert: Sequence[bool],
    observed_pm25_spike: Sequence[bool],
) -> Dict[str, float]:
    """Compute hit rate (recall), precision, and false-alarm rate against ground PM2.5 spikes."""
    pred = np.asarray(predicted_alert, dtype=bool)
    obs = np.asarray(observed_pm25_spike, dtype=bool)
    tp = int(np.sum(pred & obs))
    fp = int(np.sum(pred & ~obs))
    fn = int(np.sum(~pred & obs))
    tn = int(np.sum(~pred & ~obs))

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    far = fp / max(1, fp + tn)
    return {
        "precision": round(precision, 3),
        "recall_hit_rate": round(recall, 3),
        "false_alarm_rate": round(far, 3),
    }
