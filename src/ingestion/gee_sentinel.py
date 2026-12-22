"""Google Earth Engine (Sentinel-5P, Sentinel-2, FIRMS/MODIS) & NASA FIRMS ingestion."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from src.config import (
    HAVELI_BBOX,
    PLUME_BUFFER_RADIUS_KM,
    PUNE_EMISSION_PRIORS,
    bbox_center,
    get_settings,
)
from agrisense.ingest.geometry import parse_plot_geometry, to_ee_geometry
from agrisense.ingest.resilience import get_logger, retry_with_backoff, rolling_date_window
from src.ingestion.csv_compat import (
    generate_synthetic_haveli_datasets,
    read_haveli_csv,
    write_haveli_csv,
)

LOGGER = get_logger("agrisense.ingest.gee")


@dataclass(frozen=True)
class HotspotPoint:
    source_id: str
    name: str
    lat: float
    lon: float
    source_type: str  # "Industrial/Urban Drift" | "Biomass/Stubble Burning" | "Local Dust/Aerosol"
    intensity: float  # normalized strength [0.2 - 2.0]
    provenance: str
    detected_at: str


def _try_init_ee(project_id: str) -> Optional[Any]:
    """Initialize Google Earth Engine safely without raising on unauthenticated hosts."""
    try:
        import ee  # type: ignore

        try:
            ee.Initialize(project=project_id)
        except Exception:
            return None
        return ee
    except Exception:
        return None


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def fetch_sentinel5p_series(
    bbox: Tuple[float, float, float, float] = HAVELI_BBOX,
    days: int = 45,
    prefer_live: bool = False,
    data_dir: Optional[Path] = None,
    geojson: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, str]:
    """Fetch Sentinel-5P NO2 (OFFL/NRTI, ~5.5x3.5 km native), SO2, O3, and AER_AI."""
    settings = get_settings()
    target_dir = data_dir or settings.data_dir
    cache_path = target_dir / "haveli_sentinel5p_no2.csv"
    eff_bbox = parse_plot_geometry(geojson).bbox if geojson is not None else bbox

    if prefer_live:
        ee = _try_init_ee(settings.gee_project_id)
        if ee is not None:
            try:
                start_dt, end_dt = rolling_date_window(days=days)
                roi = to_ee_geometry(ee, geojson if geojson is not None else eff_bbox)

                # Prefer OFFL L3_NO2 (~5.5x3.5 km native, resampled ~1.1 km in GEE) with NRTI fallback
                collections = {
                    "no2_mol_m2": ("COPERNICUS/S5P/OFFL/L3_NO2", "tropospheric_NO2_column_number_density"),
                    "so2_mol_m2": ("COPERNICUS/S5P/NRTI/L3_SO2", "SO2_column_number_density"),
                    "o3_mol_m2": ("COPERNICUS/S5P/NRTI/L3_O3", "O3_column_number_density"),
                    "aer_ai": ("COPERNICUS/S5P/NRTI/L3_AER_AI", "absorbing_aerosol_index"),
                }

                merged: Optional[pd.DataFrame] = None
                for col_name, (coll_id, band) in collections.items():
                    ic = (
                        ee.ImageCollection(coll_id)
                        .filterBounds(roi)
                        .filterDate(start_dt.isoformat(), (end_dt + timedelta(days=1)).isoformat())
                        .select(band)
                    )

                    def _reduce_img(img: Any) -> Any:
                        stats = img.reduceRegion(
                            reducer=ee.Reducer.mean(),
                            geometry=roi,
                            scale=3500,
                            maxPixels=1e8,
                        )
                        return ee.Feature(
                            None,
                            {
                                "date": img.date().format("YYYY-MM-dd"),
                                col_name: stats.get(band),
                            },
                        )

                    fc = retry_with_backoff(lambda: ic.map(_reduce_img).getInfo(), retries=2, logger=LOGGER)
                    rows = [
                        f["properties"]
                        for f in fc.get("features", [])
                        if f.get("properties", {}).get(col_name) is not None
                    ]
                    sub_df = pd.DataFrame(rows)
                    if not sub_df.empty:
                        sub_df = sub_df.groupby("date", as_index=False)[col_name].mean()
                        merged = sub_df if merged is None else pd.merge(merged, sub_df, on="date", how="outer")

                if merged is not None and not merged.empty:
                    lat, lon = bbox_center(eff_bbox)
                    merged["lat"] = lat
                    merged["lon"] = lon
                    merged["provenance"] = "live"
                    merged = merged.sort_values("date").ffill().bfill().reset_index(drop=True)
                    write_haveli_csv(merged, cache_path)
                    return merged, "live"
            except Exception as exc:
                LOGGER.warning("Live Sentinel-5P fetch failed (%s); falling back to cache/synthetic.", exc)

    synthetic_s5p = generate_synthetic_haveli_datasets(days=days, bbox=eff_bbox)["s5p"]
    df, prov = read_haveli_csv(cache_path, kind="s5p", fallback_df=synthetic_s5p)
    # Backfill SO2/O3 columns if a legacy CSV only had NO2 and AER_AI
    for col in ("so2_mol_m2", "o3_mol_m2", "aer_ai"):
        if col not in df.columns:
            df[col] = synthetic_s5p[col].iloc[: len(df)].values if len(df) <= len(synthetic_s5p) else float(synthetic_s5p[col].mean())
    if "provenance" not in df.columns:
        df["provenance"] = prov
    return df, prov


def fetch_sentinel2_series(
    bbox: Tuple[float, float, float, float] = HAVELI_BBOX,
    days: int = 45,
    prefer_live: bool = False,
    data_dir: Optional[Path] = None,
    geojson: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, str]:
    """Fetch cloud-masked Sentinel-2 NDVI, NDRE, and NDMI series clipped to GeoJSON/bbox."""
    settings = get_settings()
    target_dir = data_dir or settings.data_dir
    cache_path = target_dir / "haveli_sentinel2_ndvi.csv"
    eff_bbox = parse_plot_geometry(geojson).bbox if geojson is not None else bbox

    if prefer_live:
        ee = _try_init_ee(settings.gee_project_id)
        if ee is not None:
            try:
                start_dt, end_dt = rolling_date_window(days=days)
                roi = to_ee_geometry(ee, geojson if geojson is not None else eff_bbox)

                def _mask_and_indices(img: Any) -> Any:
                    scl = img.select("SCL")
                    # Mask clouds/shadows/cirrus: keep vegetation(4), bare(5), water(6), unclassified(7)
                    mask = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7))
                    masked = img.updateMask(mask)
                    ndvi = masked.normalizedDifference(["B8", "B4"]).rename("ndvi")
                    ndre = masked.normalizedDifference(["B8", "B5"]).rename("ndre")
                    ndmi = masked.normalizedDifference(["B8", "B11"]).rename("ndmi")
                    return img.addBands([ndvi, ndre, ndmi])

                ic = (
                    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
                    .filterBounds(roi)
                    .filterDate(start_dt.isoformat(), (end_dt + timedelta(days=1)).isoformat())
                    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 45))
                    .map(_mask_and_indices)
                )

                def _reduce_s2(img: Any) -> Any:
                    stats = img.select(["ndvi", "ndre", "ndmi"]).reduceRegion(
                        reducer=ee.Reducer.mean(),
                        geometry=roi,
                        scale=20,
                        maxPixels=1e8,
                    )
                    return ee.Feature(
                        None,
                        {
                            "date": img.date().format("YYYY-MM-dd"),
                            "ndvi": stats.get("ndvi"),
                            "ndre": stats.get("ndre"),
                            "ndmi": stats.get("ndmi"),
                            "cloud_pct": img.get("CLOUDY_PIXEL_PERCENTAGE"),
                        },
                    )

                fc = retry_with_backoff(lambda: ic.map(_reduce_s2).getInfo(), retries=2, logger=LOGGER)
                rows = [
                    f["properties"]
                    for f in fc.get("features", [])
                    if f.get("properties", {}).get("ndvi") is not None
                ]
                df = pd.DataFrame(rows)
                if not df.empty:
                    lat, lon = bbox_center(eff_bbox)
                    df = df.groupby("date", as_index=False)[["ndvi", "ndre", "ndmi", "cloud_pct"]].mean()
                    df["lat"] = lat
                    df["lon"] = lon
                    df["provenance"] = "live"
                    write_haveli_csv(df, cache_path)
                    return df, "live"
            except Exception as exc:
                LOGGER.warning("Live Sentinel-2 fetch failed (%s); falling back to cache/synthetic.", exc)

    synthetic_s2 = generate_synthetic_haveli_datasets(days=days, bbox=eff_bbox)["s2"]
    df, prov = read_haveli_csv(cache_path, kind="s2", fallback_df=synthetic_s2)
    for col in ("ndre", "ndmi"):
        if col not in df.columns:
            df[col] = synthetic_s2[col].iloc[: len(df)].values if len(df) <= len(synthetic_s2) else float(synthetic_s2[col].mean())
    if "provenance" not in df.columns:
        df["provenance"] = prov
    return df, prov


def fetch_upwind_hotspots_and_fires(
    bbox: Tuple[float, float, float, float] = HAVELI_BBOX,
    buffer_km: float = PLUME_BUFFER_RADIUS_KM,
    prefer_live: bool = False,
) -> Tuple[List[HotspotPoint], str]:
    """Collect upwind industrial/kiln priors and NASA FIRMS / MODIS active fire points within buffer_km."""
    center_lat, center_lon = bbox_center(bbox)
    settings = get_settings()
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    hotspots: List[HotspotPoint] = []
    provenance = "synthetic"

    # 1. Always include verified Pune regional industrial/brick-kiln priors inside buffer
    for idx, prior in enumerate(PUNE_EMISSION_PRIORS, start=1):
        if _haversine_km(center_lat, center_lon, prior.lat, prior.lon) <= buffer_km:
            hotspots.append(
                HotspotPoint(
                    source_id=f"PRIOR-{idx:02d}",
                    name=prior.name,
                    lat=prior.lat,
                    lon=prior.lon,
                    source_type=prior.source_type,
                    intensity=prior.base_strength,
                    provenance="prior_registry",
                    detected_at=now_iso,
                )
            )

    # 2. Live NASA FIRMS VIIRS/MODIS if key is configured
    if prefer_live and settings.nasa_firms_map_key:
        try:
            deg_pad = buffer_km / 111.0
            area = f"{center_lon - deg_pad:.3f},{center_lat - deg_pad:.3f},{center_lon + deg_pad:.3f},{center_lat + deg_pad:.3f}"
            url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{settings.nasa_firms_map_key}/VIIRS_SNPP_NRT/{area}/2"
            resp = requests.get(url, timeout=8)
            if resp.status_code == 200 and "latitude" in resp.text:
                from io import StringIO

                firms_df = pd.read_csv(StringIO(resp.text))
                for i, row in firms_df.head(20).iterrows():
                    flat = float(row["latitude"])
                    flon = float(row["longitude"])
                    if _haversine_km(center_lat, center_lon, flat, flon) <= buffer_km:
                        frp = float(row.get("frp", 12.0) or 12.0)
                        hotspots.append(
                            HotspotPoint(
                                source_id=f"FIRMS-{i:03d}",
                                name=f"VIIRS Active Fire ({flat:.3f}, {flon:.3f})",
                                lat=flat,
                                lon=flon,
                                source_type="Biomass/Stubble Burning",
                                intensity=float(np.clip(frp / 20.0, 0.5, 2.0)),
                                provenance="live",
                                detected_at=now_iso,
                            )
                        )
                provenance = "live"
                return hotspots, provenance
        except Exception:
            pass

    # 3. GEE MODIS/FIRMS fallback if authenticated
    if prefer_live:
        ee = _try_init_ee(settings.gee_project_id)
        if ee is not None:
            try:
                roi = ee.Geometry.Point([center_lon, center_lat]).buffer(buffer_km * 1000.0)
                end_dt = date.today() + timedelta(days=1)
                start_dt = end_dt - timedelta(days=3)
                ic = ee.ImageCollection("FIRMS").filterBounds(roi).filterDate(start_dt.isoformat(), end_dt.isoformat())
                img = ic.select("T21").max()
                pts = img.sample(region=roi, scale=1000, numPixels=15, geometries=True).getInfo()
                for i, feat in enumerate(pts.get("features", [])):
                    coords = feat.get("geometry", {}).get("coordinates", [])
                    t21 = feat.get("properties", {}).get("T21")
                    if len(coords) == 2 and t21 is not None:
                        hotspots.append(
                            HotspotPoint(
                                source_id=f"GEE-FIRMS-{i:02d}",
                                name=f"MODIS/FIRMS Thermal ({coords[1]:.3f}, {coords[0]:.3f})",
                                lat=float(coords[1]),
                                lon=float(coords[0]),
                                source_type="Biomass/Stubble Burning",
                                intensity=float(np.clip((float(t21) - 300.0) / 40.0, 0.5, 1.8)),
                                provenance="live",
                                detected_at=now_iso,
                            )
                        )
                provenance = "live"
                return hotspots, provenance
            except Exception:
                pass

    # 4. Synthetic upwind biomass/stubble hotspots around rural Haveli fringe for offline demo/tests
    synthetic_fires = [
        HotspotPoint(
            source_id="SIM-FIRE-01",
            name="Uruli-Loni Agro-Residue Burn Cluster",
            lat=18.545,
            lon=74.085,
            source_type="Biomass/Stubble Burning",
            intensity=1.15,
            provenance="synthetic",
            detected_at=now_iso,
        ),
        HotspotPoint(
            source_id="SIM-FIRE-02",
            name="Sinhagad-Donje Fringe Burn Point",
            lat=18.395,
            lon=73.765,
            source_type="Biomass/Stubble Burning",
            intensity=0.85,
            provenance="synthetic",
            detected_at=now_iso,
        ),
    ]
    for pt in synthetic_fires:
        if _haversine_km(center_lat, center_lon, pt.lat, pt.lon) <= buffer_km:
            hotspots.append(pt)
    return hotspots, provenance
