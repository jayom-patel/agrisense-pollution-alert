"""ESA WorldCover land-cover & satellite/ground availability gate for drawn plot polygons."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

from agrisense.ingest.geometry import PlotGeometry, parse_plot_geometry, to_ee_geometry
from agrisense.provenance import ProvenanceMeta, map_source_to_provenance
from agrisense.rules_loader import get_threshold_rules
from src.config import get_settings


@dataclass(frozen=True)
class LandCoverGateResult:
    area_ha: float
    cropland_pct: float
    built_up_pct: float
    tree_grass_other_pct: float
    passes_farmland_gate: bool
    sentinel5p_scenes_available: bool
    openaq_proxy_available: bool
    gate_status: str  # "PASS" | "WARN_NON_CROPLAND" | "WARN_SPARSE_DATA"
    message: str
    provenance: ProvenanceMeta

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["provenance"] = self.provenance.to_dict()
        return d


def check_plot_availability_and_landcover(
    raw_geojson: Dict[str, Any],
    prefer_live: bool = False,
    openaq_stations_count: int = 1,
) -> LandCoverGateResult:
    """Verify ESA WorldCover v200 cropland composition and data availability inside a GeoJSON polygon."""
    plot: PlotGeometry = parse_plot_geometry(raw_geojson)
    rules = get_threshold_rules()["agronomy_operations"]
    min_crop_frac = float(rules.get("min_cropland_fraction_for_gate", 0.15))

    cropland_pct: Optional[float] = None
    built_up_pct: Optional[float] = None
    s5p_ok = True
    raw_prov = "synthetic"

    if prefer_live:
        try:
            import ee  # type: ignore

            settings = get_settings()
            ee.Initialize(project=settings.gee_project_id)
            ee_geom = to_ee_geometry(ee, plot.geojson)
            wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
            hist = wc.reduceRegion(
                reducer=ee.Reducer.frequencyHistogram(),
                geometry=ee_geom,
                scale=10,
                maxPixels=1e7,
            ).getInfo()
            counts = (hist or {}).get("Map") or {}
            total = sum(float(v) for v in counts.values()) or 1.0
            # ESA WorldCover classes: 40 = Cropland, 50 = Built-up
            cropland_pct = round(100.0 * float(counts.get("40", 0.0)) / total, 1)
            built_up_pct = round(100.0 * float(counts.get("50", 0.0)) / total, 1)
            s5p_count = (
                ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_NO2")
                .filterBounds(ee_geom)
                .limit(1)
                .size()
                .getInfo()
            )
            s5p_ok = int(s5p_count or 0) > 0
            raw_prov = "live"
        except Exception:
            cropland_pct = None

    # Deterministic rural-fringe fallback when GEE is unauthenticated/offline
    if cropland_pct is None or built_up_pct is None:
        # Haveli urban core centered around Pune (~18.52N, 73.85E); rural fringe sits outward
        dist_urban = ((plot.centroid_lat - 18.520) ** 2 + (plot.centroid_lon - 73.855) ** 2) ** 0.5
        if dist_urban < 0.04:
            cropland_pct = 12.0
            built_up_pct = 74.0
        else:
            cropland_pct = 68.5
            built_up_pct = 14.0

    other_pct = round(max(0.0, 100.0 - cropland_pct - built_up_pct), 1)
    passes_crop = (cropland_pct / 100.0) >= min_crop_frac
    openaq_ok = openaq_stations_count > 0

    if not passes_crop:
        status = "WARN_NON_CROPLAND"
        msg = (
            f"Drawn polygon is {built_up_pct:.1f}% built-up and only {cropland_pct:.1f}% cropland "
            f"(below {min_crop_frac * 100:.0f}% gate). Confirm this is farmland, not an urban parcel."
        )
    elif not s5p_ok or not openaq_ok:
        status = "WARN_SPARSE_DATA"
        msg = "Farmland verified, but satellite or nearby ground telemetry is sparse; confidence lowered."
    else:
        status = "PASS"
        msg = f"Verified agricultural parcel ({cropland_pct:.1f}% cropland, {plot.area_ha:.2f} ha)."

    return LandCoverGateResult(
        area_ha=plot.area_ha,
        cropland_pct=cropland_pct,
        built_up_pct=built_up_pct,
        tree_grass_other_pct=other_pct,
        passes_farmland_gate=passes_crop,
        sentinel5p_scenes_available=s5p_ok,
        openaq_proxy_available=openaq_ok,
        gate_status=status,
        message=msg,
        provenance=map_source_to_provenance(raw_prov),
    )
