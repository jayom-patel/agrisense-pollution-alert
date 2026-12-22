"""Shared synthetic fixtures for offline-safe AgriGuard-VS tests."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.config import HAVELI_PARCEL_PRESETS
from src.ingestion.csv_compat import generate_synthetic_haveli_datasets
from src.ingestion.gee_sentinel import HotspotPoint
from src.ingestion.meteo_client import _generate_synthetic_hourly_meteo


@pytest.fixture()
def sample_parcel():
    return HAVELI_PARCEL_PRESETS["Uruli Kanchan — Grapes & Pomegranate"]


@pytest.fixture()
def synthetic_haveli_data():
    return generate_synthetic_haveli_datasets(days=45, end_date=date(2026, 12, 4), seed=42)


@pytest.fixture()
def synthetic_meteo_48h() -> pd.DataFrame:
    return _generate_synthetic_hourly_meteo(hours=48, seed=42)


@pytest.fixture()
def sample_hotspots():
    return [
        HotspotPoint(
            source_id="TEST-IND-1",
            name="Upwind MIDC West",
            lat=18.485,
            lon=73.980,
            source_type="Industrial/Urban Drift",
            intensity=1.25,
            provenance="synthetic",
            detected_at="2026-12-04T00:00:00Z",
        ),
        HotspotPoint(
            source_id="TEST-FIRE-1",
            name="Upwind Fire NW",
            lat=18.540,
            lon=73.990,
            source_type="Biomass/Stubble Burning",
            intensity=1.10,
            provenance="synthetic",
            detected_at="2026-12-04T00:00:00Z",
        ),
    ]
