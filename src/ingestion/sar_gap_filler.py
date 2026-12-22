"""Module F1-F2: Sentinel-1 SAR Cloud Gap-Filler & Mixed-Pixel Pure-Core Guard."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from agrisense.ingest.geometry import bbox_to_polygon_geojson, parse_plot_geometry
from src.config import HAVELI_BBOX, bbox_center, get_settings

try:
    from sklearn.ensemble import RandomForestRegressor
except ImportError:  # pragma: no cover - fallback only if sklearn not yet installed
    RandomForestRegressor = None  # type: ignore[assignment]


@dataclass(frozen=True)
class PureCoreGeometryResult:
    original_area_ha: float
    core_area_ha: float
    inward_buffer_m: float
    core_bbox: Tuple[float, float, float, float]
    core_geojson: Dict[str, Any]
    small_plot_caution: bool
    caution_badge: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def apply_inward_buffer_guard(
    raw_geojson_or_bbox: Dict[str, Any] | Tuple[float, float, float, float],
    inward_buffer_m: float = 10.0,
    small_plot_threshold_ha: float = 0.25,
) -> PureCoreGeometryResult:
    """Apply an inward buffer (default 10 m) to eliminate boundary mixed-pixel contamination."""
    if isinstance(raw_geojson_or_bbox, dict):
        plot = parse_plot_geometry(raw_geojson_or_bbox)
        geojson = plot.geojson
        orig_bbox = plot.bbox
        orig_area = plot.area_ha
        c_lat = plot.centroid_lat
    else:
        orig_bbox = raw_geojson_or_bbox
        geojson = bbox_to_polygon_geojson(orig_bbox)
        plot = parse_plot_geometry(geojson)
        orig_area = plot.area_ha
        c_lat = plot.centroid_lat

    min_lon, min_lat, max_lon, max_lat = orig_bbox
    lat_deg_buf = inward_buffer_m / 111320.0
    lon_deg_buf = inward_buffer_m / (111320.0 * max(0.2, math.cos(math.radians(c_lat))))

    span_lat = max_lat - min_lat
    span_lon = max_lon - min_lon
    # Clamp inward buffer to at most 35% of parcel span so tiny polygons stay valid
    eff_lat_buf = min(lat_deg_buf, 0.35 * span_lat)
    eff_lon_buf = min(lon_deg_buf, 0.35 * span_lon)

    core_bbox = (
        round(min_lon + eff_lon_buf, 6),
        round(min_lat + eff_lat_buf, 6),
        round(max_lon - eff_lon_buf, 6),
        round(max_lat - eff_lat_buf, 6),
    )

    if geojson["type"] == "Polygon":
        c_lon = plot.centroid_lon
        new_ring: List[List[float]] = []
        for pt in geojson["coordinates"][0]:
            lon_v, lat_v = float(pt[0]), float(pt[1])
            d_lon = lon_v - c_lon
            d_lat = lat_v - c_lat
            norm = math.hypot(d_lon * 111320.0 * max(0.2, math.cos(math.radians(c_lat))), d_lat * 111320.0)
            if norm > 1e-6:
                shrink = max(0.25, 1.0 - inward_buffer_m / norm)
                new_ring.append([round(c_lon + d_lon * shrink, 6), round(c_lat + d_lat * shrink, 6)])
            else:
                new_ring.append([lon_v, lat_v])
        core_geojson: Dict[str, Any] = {"type": "Polygon", "coordinates": [new_ring]}
    else:
        core_geojson = bbox_to_polygon_geojson(core_bbox)

    core_area = parse_plot_geometry(core_geojson).area_ha
    small_caution = orig_area < small_plot_threshold_ha
    badge = (
        f"Small-Plot Mixed-Pixel Caution ({orig_area:.2f} ha < {small_plot_threshold_ha:.2f} ha)"
        if small_caution
        else f"Pure-Core Verified ({core_area:.2f} ha after {inward_buffer_m:.0f}m inward buffer)"
    )

    return PureCoreGeometryResult(
        original_area_ha=orig_area,
        core_area_ha=core_area,
        inward_buffer_m=inward_buffer_m,
        core_bbox=core_bbox,
        core_geojson=core_geojson,
        small_plot_caution=small_caution,
        caution_badge=badge,
    )


def fetch_sentinel1_sar_series(
    bbox: Tuple[float, float, float, float] = HAVELI_BBOX,
    days: int = 45,
    prefer_live: bool = False,
    geojson: Optional[Dict[str, Any]] = None,
    seed: int = 42,
) -> Tuple[pd.DataFrame, str]:
    """Pull Sentinel-1 GRD (COPERNICUS/S1_GRD, IW, VV & VH) with synthetic offline fallback."""
    settings = get_settings()
    if prefer_live:
        try:
            import ee  # type: ignore

            ee.Initialize(project=settings.gee_project_id)
            end_dt = date.today()
            start_dt = end_dt - timedelta(days=days)
            roi = (
                ee.Geometry.Polygon(geojson["coordinates"])
                if geojson is not None and geojson.get("type") == "Polygon"
                else ee.Geometry.Rectangle(list(bbox))
            )
            s1 = (
                ee.ImageCollection("COPERNICUS/S1_GRD")
                .filterBounds(roi)
                .filterDate(start_dt.isoformat(), (end_dt + timedelta(days=1)).isoformat())
                .filter(ee.Filter.eq("instrumentMode", "IW"))
                .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
                .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
                .select(["VV", "VH"])
            )

            def _reduce_s1(img: Any) -> Any:
                stats = img.reduceRegion(reducer=ee.Reducer.mean(), geometry=roi, scale=10, maxPixels=1e8)
                return ee.Feature(
                    None,
                    {
                        "date": img.date().format("YYYY-MM-dd"),
                        "vv_db": stats.get("VV"),
                        "vh_db": stats.get("VH"),
                    },
                )

            fc = s1.map(_reduce_s1).getInfo()
            rows = [
                f["properties"]
                for f in fc.get("features", [])
                if f.get("properties", {}).get("vv_db") is not None
                and f.get("properties", {}).get("vh_db") is not None
            ]
            if rows:
                df = pd.DataFrame(rows).groupby("date", as_index=False)[["vv_db", "vh_db"]].mean()
                df["vh_vv_ratio"] = df["vh_db"] / df["vv_db"].replace(0.0, np.nan)
                df["day_of_year"] = pd.to_datetime(df["date"]).dt.dayofyear
                df["provenance"] = "live"
                return df.sort_values("date").reset_index(drop=True), "live"
        except Exception:
            pass

    # Deterministic physically correlated SAR backscatter time series for Haveli crops
    rng = np.random.default_rng(seed)
    end_dt = date.today()
    dates = [(end_dt - timedelta(days=days - 1 - i)).isoformat() for i in range(days)]
    t = np.arange(days, dtype=float)
    canopy_wave = 0.5 * np.sin(2 * np.pi * t / 40.0) - 0.8 * np.exp(-0.5 * ((t - 38.0) / 3.0) ** 2)
    vv_db = np.clip(-9.8 + 0.9 * canopy_wave + rng.normal(0.0, 0.25, size=days), -15.0, -5.0)
    vh_db = np.clip(-16.2 + 1.4 * canopy_wave + rng.normal(0.0, 0.30, size=days), -23.0, -10.0)
    doy = [int(pd.Timestamp(d).dayofyear) for d in dates]
    lat, lon = bbox_center(bbox)

    sar_df = pd.DataFrame(
        {
            "date": dates,
            "lat": lat,
            "lon": lon,
            "vv_db": np.round(vv_db, 3),
            "vh_db": np.round(vh_db, 3),
            "vh_vv_ratio": np.round(vh_db / vv_db, 4),
            "day_of_year": doy,
            "provenance": "synthetic",
        }
    )
    return sar_df, "synthetic"


def gap_fill_optical_with_sar(
    s2_df: pd.DataFrame,
    sar_df: pd.DataFrame,
    cloud_threshold_pct: float = 20.0,
    random_state: int = 42,
) -> pd.DataFrame:
    """Train RandomForestRegressor on clear-sky S2 points and gap-fill cloudy (>20%) S2 dates from SAR."""
    if s2_df.empty or sar_df.empty:
        out = s2_df.copy()
        if not out.empty and "source" not in out.columns:
            out["source"] = "OPTICAL_S2"
        return out

    s2 = s2_df.copy()
    sar = sar_df.copy()
    s2["date"] = pd.to_datetime(s2["date"]).dt.strftime("%Y-%m-%d")
    sar["date"] = pd.to_datetime(sar["date"]).dt.strftime("%Y-%m-%d")

    merged = pd.merge(
        s2,
        sar[["date", "vv_db", "vh_db", "vh_vv_ratio", "day_of_year"]],
        on="date",
        how="outer",
    ).sort_values("date").reset_index(drop=True)

    for col in ("vv_db", "vh_db", "vh_vv_ratio", "day_of_year"):
        merged[col] = pd.to_numeric(merged[col], errors="coerce").interpolate().bfill().ffill()
    merged["cloud_pct"] = pd.to_numeric(merged.get("cloud_pct", 0.0), errors="coerce").fillna(100.0)

    clear_mask = (
        (merged["cloud_pct"] <= cloud_threshold_pct)
        & merged["ndvi"].notna()
        & merged["ndre"].notna()
    )
    cloudy_mask = ~clear_mask

    merged["source"] = "OPTICAL_S2"
    if int(clear_mask.sum()) >= 4 and int(cloudy_mask.sum()) > 0:
        features = ["vv_db", "vh_db", "vh_vv_ratio", "day_of_year"]
        x_train = merged.loc[clear_mask, features].to_numpy(dtype=float)
        x_pred = merged.loc[cloudy_mask, features].to_numpy(dtype=float)

        for target in ("ndvi", "ndre"):
            y_train = pd.to_numeric(merged.loc[clear_mask, target], errors="coerce").to_numpy(dtype=float)
            if RandomForestRegressor is not None:
                model = RandomForestRegressor(n_estimators=60, max_depth=6, random_state=random_state)
                model.fit(x_train, y_train)
                preds = model.predict(x_pred)
            else:  # pragma: no cover - numpy fallback
                x_aug = np.column_stack([np.ones(len(x_train)), x_train])
                beta, *_ = np.linalg.lstsq(x_aug, y_train, rcond=None)
                preds = np.column_stack([np.ones(len(x_pred)), x_pred]) @ beta
            merged.loc[cloudy_mask, target] = np.round(np.clip(preds, -0.2, 0.95), 4)

        if "ndmi" in merged.columns:
            merged["ndmi"] = pd.to_numeric(merged["ndmi"], errors="coerce").interpolate().bfill().ffill()
        merged.loc[cloudy_mask, "source"] = "SAR_GAP_FILLED"
    elif int(cloudy_mask.sum()) > 0:
        # Insufficient clear observations to train RF; interpolate and still mark non-clear points
        for target in ("ndvi", "ndre", "ndmi"):
            if target in merged.columns:
                merged[target] = pd.to_numeric(merged[target], errors="coerce").interpolate().bfill().ffill()
        merged.loc[cloudy_mask, "source"] = "SAR_GAP_FILLED"

    return merged
