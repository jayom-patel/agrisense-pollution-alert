"""GeoJSON Polygon preservation utilities (never collapse irregular polygons unless explicitly asked)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class PlotGeometry:
    geojson: Dict[str, Any]
    bbox: Tuple[float, float, float, float]  # (min_lon, min_lat, max_lon, max_lat)
    centroid_lat: float
    centroid_lon: float
    area_ha: float
    is_irregular_polygon: bool


def extract_polygon_geojson(raw_geo: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a GeoJSON Feature, FeatureCollection, or Polygon into a Polygon/MultiPolygon dict."""
    gtype = raw_geo.get("type")
    if gtype == "FeatureCollection":
        features = raw_geo.get("features") or []
        if not features:
            raise ValueError("Empty GeoJSON FeatureCollection.")
        return extract_polygon_geojson(features[0])
    if gtype == "Feature":
        geom = raw_geo.get("geometry")
        if not isinstance(geom, dict):
            raise ValueError("GeoJSON Feature missing 'geometry'.")
        return extract_polygon_geojson(geom)
    if gtype in {"Polygon", "MultiPolygon"}:
        coords = raw_geo.get("coordinates")
        if not coords:
            raise ValueError(f"GeoJSON {gtype} has empty coordinates.")
        return {"type": gtype, "coordinates": coords}
    raise ValueError(f"Unsupported GeoJSON geometry type: {gtype}")


def bbox_to_polygon_geojson(bbox: Tuple[float, float, float, float]) -> Dict[str, Any]:
    min_lon, min_lat, max_lon, max_lat = bbox
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [min_lon, min_lat],
                [max_lon, min_lat],
                [max_lon, max_lat],
                [min_lon, max_lat],
                [min_lon, min_lat],
            ]
        ],
    }


def _ring_area_ha_and_centroid(ring: Sequence[Sequence[float]]) -> Tuple[float, float, float]:
    if len(ring) < 4:
        raise ValueError("Polygon exterior ring must have at least 4 coordinates (closed).")
    lons = [float(pt[0]) for pt in ring]
    lats = [float(pt[1]) for pt in ring]
    ref_lat = sum(lats[:-1]) / max(1, len(lats) - 1)
    ref_lon = sum(lons[:-1]) / max(1, len(lons) - 1)

    lat_scale = 111320.0
    lon_scale = 111320.0 * max(0.2, math.cos(math.radians(ref_lat)))

    xs = [(lon - ref_lon) * lon_scale for lon in lons]
    ys = [(lat - ref_lat) * lat_scale for lat in lats]

    # Shoelace area in m^2
    twice_area = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(len(xs) - 1):
        cross = xs[i] * ys[i + 1] - xs[i + 1] * ys[i]
        twice_area += cross
        cx += (xs[i] + xs[i + 1]) * cross
        cy += (ys[i] + ys[i + 1]) * cross

    area_m2 = abs(twice_area) / 2.0
    if abs(twice_area) > 1e-6:
        cx /= 3.0 * twice_area
        cy /= 3.0 * twice_area
    else:
        cx, cy = 0.0, 0.0

    centroid_lon = ref_lon + cx / lon_scale
    centroid_lat = ref_lat + cy / lat_scale
    return round(area_m2 / 10000.0, 3), round(centroid_lat, 6), round(centroid_lon, 6)


def parse_plot_geometry(raw_geo: Dict[str, Any]) -> PlotGeometry:
    """Parse any Polygon/Feature GeoJSON preserving exact ring vertices alongside derived bbox/area."""
    poly = extract_polygon_geojson(raw_geo)
    if poly["type"] == "Polygon":
        outer_ring: List[Sequence[float]] = poly["coordinates"][0]
    else:
        outer_ring = poly["coordinates"][0][0]

    lons = [float(pt[0]) for pt in outer_ring]
    lats = [float(pt[1]) for pt in outer_ring]
    bbox = (min(lons), min(lats), max(lons), max(lats))
    area_ha, c_lat, c_lon = _ring_area_ha_and_centroid(outer_ring)

    # Check if polygon is strictly an axis-aligned 4-corner rectangle
    unique_pts = {(round(pt[0], 6), round(pt[1], 6)) for pt in outer_ring[:-1]}
    is_rect = len(unique_pts) == 4 and len({round(x, 6) for x in lons}) == 2 and len({round(y, 6) for y in lats}) == 2
    return PlotGeometry(
        geojson=poly,
        bbox=bbox,
        centroid_lat=c_lat,
        centroid_lon=c_lon,
        area_ha=area_ha,
        is_irregular_polygon=not is_rect,
    )


def to_ee_geometry(ee_module: Any, raw_geo_or_bbox: Dict[str, Any] | Tuple[float, float, float, float]) -> Any:
    """Convert a GeoJSON Polygon or bbox tuple into an Earth Engine Geometry."""
    if isinstance(raw_geo_or_bbox, dict):
        poly = extract_polygon_geojson(raw_geo_or_bbox)
        if poly["type"] == "Polygon":
            return ee_module.Geometry.Polygon(poly["coordinates"])
        return ee_module.Geometry.MultiPolygon(poly["coordinates"])
    return ee_module.Geometry.Rectangle(list(raw_geo_or_bbox))
