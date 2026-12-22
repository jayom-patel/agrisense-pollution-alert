"""P0 verification tests: GeoJSON geometry, WorldCover gate, 3x3 NDVI zoning, resilience, rules & i18n."""

from __future__ import annotations

import pytest

from agrisense.i18n.loader import SUPPORTED_LANGUAGES, check_i18n_key_parity, load_locale
from agrisense.ingest.geometry import parse_plot_geometry
from agrisense.ingest.landcover_gate import check_plot_availability_and_landcover
from agrisense.ingest.plot_zones import compute_plot_zones
from agrisense.ingest.resilience import (
    is_series_stale,
    normalize_aq_unit,
    retry_with_backoff,
    rolling_date_window,
)
from agrisense.provenance import format_metric_with_provenance, map_source_to_provenance
from agrisense.rules_loader import get_crop_rules, get_threshold_rules


def test_irregular_geojson_polygon_preserved():
    irregular = {
        "type": "Feature",
        "properties": {"name": "L-shaped Haveli plot"},
        "geometry": {
            "type": "Polygon",
            "coordinates": [
                [
                    [74.050, 18.460],
                    [74.060, 18.460],
                    [74.060, 18.465],
                    [74.054, 18.465],
                    [74.054, 18.470],
                    [74.050, 18.470],
                    [74.050, 18.460],
                ]
            ],
        },
    }
    parsed = parse_plot_geometry(irregular)
    assert parsed.is_irregular_polygon is True
    assert len(parsed.geojson["coordinates"][0]) == 7
    assert parsed.area_ha > 0.0
    assert 18.460 <= parsed.centroid_lat <= 18.470


def test_worldcover_gate_rural_vs_urban_core():
    rural_poly = {
        "type": "Polygon",
        "coordinates": [[[74.05, 18.46], [74.06, 18.46], [74.06, 18.47], [74.05, 18.47], [74.05, 18.46]]],
    }
    urban_poly = {
        "type": "Polygon",
        "coordinates": [[[73.850, 18.515], [73.860, 18.515], [73.860, 18.525], [73.850, 18.525], [73.850, 18.515]]],
    }
    rural_res = check_plot_availability_and_landcover(rural_poly, prefer_live=False)
    urban_res = check_plot_availability_and_landcover(urban_poly, prefer_live=False)

    assert rural_res.passes_farmland_gate is True
    assert rural_res.gate_status == "PASS"
    assert urban_res.passes_farmland_gate is False
    assert urban_res.gate_status == "WARN_NON_CROPLAND"


def test_plot_zones_3x3_output(tmp_path):
    poly = {
        "type": "Polygon",
        "coordinates": [[[73.96, 18.49], [73.99, 18.49], [73.99, 18.52], [73.96, 18.52], [73.96, 18.49]]],
    }
    out_json = tmp_path / "plot_zones.json"
    zoning = compute_plot_zones(poly, window_days=30, prefer_live=False, output_json_path=out_json)
    assert len(zoning.cells) == 9
    assert out_json.exists()
    assert zoning.provenance.provenance in {"satellite-modelled", "inferred"}


def test_unit_normalization_staleness_and_retry():
    ug_val, unit = normalize_aq_unit(0.05, "ppm", "no2", temp_c=25.0)
    assert unit == "ug/m3"
    assert 90.0 < ug_val < 98.0  # 0.05 ppm NO2 ~ 94 ug/m3 at 25C

    start_dt, end_dt = rolling_date_window(days=30)
    assert (end_dt - start_dt).days == 29

    stale, age = is_series_stale("2026-01-01", max_age_days=3)
    assert stale is True and age is not None and age > 3

    attempts = {"n": 0}

    def _flaky():
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise RuntimeError("transient")
        return "ok"

    assert retry_with_backoff(_flaky, retries=3, base_delay_s=0.01) == "ok"


def test_provenance_never_treats_missing_as_clean():
    missing_meta = map_source_to_provenance("missing")
    txt = format_metric_with_provenance(None, "ug/m3", missing_meta)
    assert "Unknown" in txt
    assert "unknown" in txt


def test_yaml_rules_and_i18n_key_parity():
    crops = get_crop_rules()
    thresholds = get_threshold_rules()
    assert "reviewed_by" in crops["metadata"]
    assert "source" in thresholds["ground_aq_absolute_ug_m3"]["no2_24h"]

    missing = check_i18n_key_parity()
    assert missing == {}, f"i18n key mismatch: {missing}"
    for code in SUPPORTED_LANGUAGES:
        loc = load_locale(code)
        assert "mandatory_disclaimer" in loc and loc["mandatory_disclaimer"]
