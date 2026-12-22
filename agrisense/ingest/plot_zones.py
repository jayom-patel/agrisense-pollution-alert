"""3x3 Sentinel-2 SR cloud-masked NDVI plot zoning clipped to GeoJSON polygon."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from agrisense.ingest.geometry import parse_plot_geometry
from agrisense.ingest.resilience import rolling_date_window
from agrisense.provenance import ProvenanceMeta, map_source_to_provenance
from src.config import get_settings


@dataclass(frozen=True)
class PlotZoneCell:
    cell_id: str
    row: int
    col: int
    edge_label: str
    bbox: List[float]
    ndvi_median: Optional[float]
    status: str  # "weak" | "moderate" | "healthy" | "unknown"


@dataclass(frozen=True)
class PlotZoningResult:
    area_ha: float
    window_days: int
    cells: List[PlotZoneCell]
    weak_cells: List[str]
    provenance: ProvenanceMeta

    def to_dict(self) -> Dict[str, Any]:
        return {
            "area_ha": self.area_ha,
            "window_days": self.window_days,
            "weak_cells": self.weak_cells,
            "provenance": self.provenance.to_dict(),
            "cells": [asdict(c) for c in self.cells],
        }


EDGE_LABELS = {
    (0, 0): "NW",
    (0, 1): "N",
    (0, 2): "NE",
    (1, 0): "W",
    (1, 1): "Center",
    (1, 2): "E",
    (2, 0): "SW",
    (2, 1): "S",
    (2, 2): "SE",
}


def compute_plot_zones(
    raw_geojson: Dict[str, Any],
    window_days: int = 30,
    prefer_live: bool = False,
    output_json_path: Optional[Path] = None,
) -> PlotZoningResult:
    """Compute a 3x3 NDVI grid over the plot polygon using Sentinel-2 SR SCL cloud-masked median."""
    plot = parse_plot_geometry(raw_geojson)
    min_lon, min_lat, max_lon, max_lat = plot.bbox
    lon_step = (max_lon - min_lon) / 3.0
    lat_step = (max_lat - min_lat) / 3.0

    ee_mod = None
    s2_median = None
    raw_prov = "synthetic"

    if prefer_live:
        try:
            import ee  # type: ignore

            settings = get_settings()
            ee.Initialize(project=settings.gee_project_id)
            start_dt, end_dt = rolling_date_window(days=window_days)

            def _mask(img: Any) -> Any:
                scl = img.select("SCL")
                mask = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7))
                return img.updateMask(mask).normalizedDifference(["B8", "B4"]).rename("ndvi")

            ee_geom = ee.Geometry.Polygon(plot.geojson["coordinates"]) if plot.geojson["type"] == "Polygon" else ee.Geometry.MultiPolygon(plot.geojson["coordinates"])
            s2_median = (
                ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
                .filterBounds(ee_geom)
                .filterDate(start_dt.isoformat(), (end_dt + timedelta(days=1)).isoformat())
                .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 45))
                .map(_mask)
                .median()
            )
            ee_mod = ee
            raw_prov = "live"
        except Exception:
            ee_mod = None
            s2_median = None

    rng = np.random.default_rng(int(abs(plot.centroid_lat * 10000 + plot.centroid_lon * 10000)))
    cells: List[PlotZoneCell] = []

    for r in range(3):
        # Row 0 = North (top), Row 2 = South (bottom)
        cell_max_lat = max_lat - r * lat_step
        cell_min_lat = cell_max_lat - lat_step
        for c in range(3):
            cell_min_lon = min_lon + c * lon_step
            cell_max_lon = cell_min_lon + lon_step
            cell_bbox = [round(cell_min_lon, 6), round(cell_min_lat, 6), round(cell_max_lon, 6), round(cell_max_lat, 6)]
            ndvi_val: Optional[float] = None

            if ee_mod is not None and s2_median is not None:
                try:
                    stat = s2_median.reduceRegion(
                        reducer=ee_mod.Reducer.mean(),
                        geometry=ee_mod.Geometry.Rectangle(cell_bbox),
                        scale=10,
                        maxPixels=1e6,
                    ).getInfo()
                    raw_val = (stat or {}).get("ndvi")
                    if raw_val is not None:
                        ndvi_val = round(float(raw_val), 4)
                except Exception:
                    ndvi_val = None

            if ndvi_val is None and raw_prov != "live":
                # Realistic spatial gradient (slightly lower NDVI on exposed W/NW upwind edge)
                edge_penalty = -0.09 if (r, c) in {(0, 0), (1, 0)} else 0.0
                ndvi_val = round(float(np.clip(0.62 + edge_penalty + rng.normal(0.0, 0.04), 0.15, 0.88)), 4)

            if ndvi_val is None:
                status = "unknown"
            elif ndvi_val < 0.45:
                status = "weak"
            elif ndvi_val < 0.58:
                status = "moderate"
            else:
                status = "healthy"

            edge = EDGE_LABELS[(r, c)]
            cells.append(
                PlotZoneCell(
                    cell_id=f"Z-{r + 1}{c + 1}-{edge}",
                    row=r,
                    col=c,
                    edge_label=edge,
                    bbox=cell_bbox,
                    ndvi_median=ndvi_val,
                    status=status,
                )
            )

    weak = [cell.cell_id for cell in cells if cell.status == "weak"]
    result = PlotZoningResult(
        area_ha=plot.area_ha,
        window_days=window_days,
        cells=cells,
        weak_cells=weak,
        provenance=map_source_to_provenance(raw_prov),
    )

    if output_json_path is not None:
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        output_json_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    return result
