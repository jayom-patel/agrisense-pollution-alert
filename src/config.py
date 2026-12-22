"""Central configuration, environment variables, geofences, and crop sensitivity tables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional in minimal test envs
    load_dotenv = None


ROOT_DIR = Path(__file__).resolve().parent.parent


def _load_env() -> None:
    if load_dotenv is not None:
        env_path = ROOT_DIR / ".env"
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)
        else:
            load_dotenv(override=False)


_load_env()


# Pilot Region: Haveli Rural Fringe, Pune, Maharashtra, India
# Format: (min_lon, min_lat, max_lon, max_lat)
HAVELI_BBOX: Tuple[float, float, float, float] = (73.70, 18.35, 74.10, 18.70)
HAVELI_CENTER: Tuple[float, float] = (18.525, 73.90)  # (lat, lon)

OPENAQ_PROXY_RADIUS_KM: float = 25.0
PLUME_BUFFER_RADIUS_KM: float = 40.0

SUPPORTED_CROPS: Tuple[str, ...] = (
    "Sugarcane",
    "Onion",
    "Tomato",
    "Grapes",
    "Pomegranate",
    "Leafy Vegetables",
)

GROWTH_STAGES: Tuple[str, ...] = (
    "Seedling",
    "Vegetative",
    "Flowering/Pollination",
    "Fruiting/Maturity",
)


@dataclass(frozen=True)
class FarmParcelPreset:
    name: str
    village: str
    bbox: Tuple[float, float, float, float]  # (min_lon, min_lat, max_lon, max_lat)
    default_crop: str
    default_stage: str
    area_ha: float


HAVELI_PARCEL_PRESETS: Dict[str, FarmParcelPreset] = {
    "Manjari Bk — Sugarcane Fringe": FarmParcelPreset(
        name="Manjari Bk — Sugarcane Fringe",
        village="Manjari Budruk, Haveli",
        bbox=(73.960, 18.490, 73.995, 18.525),
        default_crop="Sugarcane",
        default_stage="Vegetative",
        area_ha=12.4,
    ),
    "Uruli Kanchan — Grapes & Pomegranate": FarmParcelPreset(
        name="Uruli Kanchan — Grapes & Pomegranate",
        village="Uruli Kanchan, Haveli",
        bbox=(74.045, 18.455, 74.085, 18.495),
        default_crop="Grapes",
        default_stage="Flowering/Pollination",
        area_ha=8.6,
    ),
    "Wagholi-Kesnand — Leafy Veg & Onion": FarmParcelPreset(
        name="Wagholi-Kesnand — Leafy Veg & Onion",
        village="Kesnand / Wagholi, Haveli",
        bbox=(73.975, 18.555, 74.015, 18.590),
        default_crop="Leafy Vegetables",
        default_stage="Vegetative",
        area_ha=5.2,
    ),
    "Nanded-Khadakwasla — Tomato Cluster": FarmParcelPreset(
        name="Nanded-Khadakwasla — Tomato Cluster",
        village="Nanded / Kirkitwadi, Haveli",
        bbox=(73.775, 18.430, 73.815, 18.468),
        default_crop="Tomato",
        default_stage="Flowering/Pollination",
        area_ha=6.8,
    ),
}


@dataclass(frozen=True)
class EmissionPriorZone:
    name: str
    lat: float
    lon: float
    source_type: str  # "Industrial/Urban Drift" | "Biomass/Stubble Burning" | "Local Dust/Aerosol"
    base_strength: float  # dimensionless emission prior [0.5 - 1.5]


# Regional industrial MIDC & brick-kiln corridors within ~40 km of Haveli
PUNE_EMISSION_PRIORS: List[EmissionPriorZone] = [
    EmissionPriorZone("Bhosari MIDC", 18.630, 73.840, "Industrial/Urban Drift", 1.25),
    EmissionPriorZone("Chakan MIDC", 18.760, 73.850, "Industrial/Urban Drift", 1.15),
    EmissionPriorZone("Hadapsar-Ramtekdi Industrial", 18.505, 73.925, "Industrial/Urban Drift", 1.10),
    EmissionPriorZone("Ranjangaon MIDC Corridor", 18.755, 74.245, "Industrial/Urban Drift", 1.20),
    EmissionPriorZone("Wagholi-Kesnand Brick Kiln Belt", 18.580, 74.015, "Local Dust/Aerosol", 1.05),
    EmissionPriorZone("Theur-Lonikand Kiln & Agro-Waste", 18.565, 74.060, "Biomass/Stubble Burning", 1.00),
]


# Sentinel-5P agronomic normalization anchors
# Units: NO2/SO2/O3 in mol/m^2 (tropospheric/total column), AER_AI dimensionless index
POLLUTANT_BASELINES: Dict[str, Dict[str, float]] = {
    "no2_mol_m2": {"background": 2.5e-5, "elevated": 1.1e-4, "severe": 2.2e-4},
    "so2_mol_m2": {"background": 1.0e-4, "elevated": 4.5e-4, "severe": 9.0e-4},
    "o3_mol_m2": {"background": 0.115, "elevated": 0.138, "severe": 0.160},
    "aer_ai": {"background": 0.20, "elevated": 1.40, "severe": 2.80},
}


# Crop & growth-stage physiological parameters for Module B (VSURS)
CROP_SENSITIVITY_TABLE: Dict[str, Dict[str, object]] = {
    "Sugarcane": {
        "stage_weights": {
            "Seedling": 1.15,
            "Vegetative": 1.00,
            "Flowering/Pollination": 1.05,
            "Fruiting/Maturity": 0.85,
        },
        "t_opt_c": 30.0,
        "t_min_c": 12.0,
        "t_max_c": 44.0,
        "vpd_opt_kpa": 1.4,
        "vpd_crit_kpa": 3.2,
        "pollutant_weights": {"no2": 0.30, "so2": 0.25, "o3": 0.30, "aer_ai": 0.15},
        "acid_burn_sensitivity": 0.85,
    },
    "Onion": {
        "stage_weights": {
            "Seedling": 1.25,
            "Vegetative": 1.10,
            "Flowering/Pollination": 1.20,
            "Fruiting/Maturity": 0.95,
        },
        "t_opt_c": 24.0,
        "t_min_c": 8.0,
        "t_max_c": 38.0,
        "vpd_opt_kpa": 1.1,
        "vpd_crit_kpa": 2.6,
        "pollutant_weights": {"no2": 0.25, "so2": 0.30, "o3": 0.30, "aer_ai": 0.15},
        "acid_burn_sensitivity": 1.10,
    },
    "Tomato": {
        "stage_weights": {
            "Seedling": 1.25,
            "Vegetative": 1.10,
            "Flowering/Pollination": 1.40,
            "Fruiting/Maturity": 1.05,
        },
        "t_opt_c": 25.0,
        "t_min_c": 10.0,
        "t_max_c": 38.0,
        "vpd_opt_kpa": 1.0,
        "vpd_crit_kpa": 2.5,
        "pollutant_weights": {"no2": 0.25, "so2": 0.25, "o3": 0.35, "aer_ai": 0.15},
        "acid_burn_sensitivity": 1.20,
    },
    "Grapes": {
        "stage_weights": {
            "Seedling": 1.10,
            "Vegetative": 1.05,
            "Flowering/Pollination": 1.45,
            "Fruiting/Maturity": 1.25,
        },
        "t_opt_c": 26.0,
        "t_min_c": 10.0,
        "t_max_c": 40.0,
        "vpd_opt_kpa": 1.3,
        "vpd_crit_kpa": 2.9,
        "pollutant_weights": {"no2": 0.20, "so2": 0.35, "o3": 0.30, "aer_ai": 0.15},
        "acid_burn_sensitivity": 1.35,
    },
    "Pomegranate": {
        "stage_weights": {
            "Seedling": 1.10,
            "Vegetative": 0.95,
            "Flowering/Pollination": 1.30,
            "Fruiting/Maturity": 1.10,
        },
        "t_opt_c": 28.0,
        "t_min_c": 10.0,
        "t_max_c": 42.0,
        "vpd_opt_kpa": 1.5,
        "vpd_crit_kpa": 3.4,
        "pollutant_weights": {"no2": 0.25, "so2": 0.25, "o3": 0.30, "aer_ai": 0.20},
        "acid_burn_sensitivity": 1.00,
    },
    "Leafy Vegetables": {
        "stage_weights": {
            "Seedling": 1.35,
            "Vegetative": 1.35,
            "Flowering/Pollination": 1.25,
            "Fruiting/Maturity": 1.20,
        },
        "t_opt_c": 22.0,
        "t_min_c": 8.0,
        "t_max_c": 36.0,
        "vpd_opt_kpa": 0.9,
        "vpd_crit_kpa": 2.2,
        "pollutant_weights": {"no2": 0.28, "so2": 0.27, "o3": 0.28, "aer_ai": 0.17},
        "acid_burn_sensitivity": 1.40,
    },
}


@dataclass(frozen=True)
class Settings:
    gee_project_id: str
    openaq_api_key: str
    nasa_firms_map_key: str
    twilio_account_sid: str
    twilio_auth_token: str
    twilio_from_number: str
    twilio_whatsapp_from: str
    whatsapp_cloud_access_token: str
    whatsapp_phone_number_id: str
    alert_mode: str
    data_dir: Path


def get_settings() -> Settings:
    """Return environment-backed settings without ever embedding hardcoded secrets."""
    _load_env()
    raw_data_dir = os.getenv("AGRIGUARD_DATA_DIR", "data").strip() or "data"
    data_path = Path(raw_data_dir)
    if not data_path.is_absolute():
        data_path = ROOT_DIR / data_path

    mode = os.getenv("AGRIGUARD_ALERT_MODE", "dry_run").strip().lower() or "dry_run"
    if mode not in {"dry_run", "twilio", "whatsapp_cloud"}:
        mode = "dry_run"

    return Settings(
        gee_project_id=os.getenv("GEE_PROJECT_ID", "agriculture-alert-system").strip()
        or "agriculture-alert-system",
        openaq_api_key=os.getenv("OPENAQ_API_KEY", "").strip(),
        nasa_firms_map_key=os.getenv("NASA_FIRMS_MAP_KEY", "").strip(),
        twilio_account_sid=os.getenv("TWILIO_ACCOUNT_SID", "").strip(),
        twilio_auth_token=os.getenv("TWILIO_AUTH_TOKEN", "").strip(),
        twilio_from_number=os.getenv("TWILIO_FROM_NUMBER", "").strip(),
        twilio_whatsapp_from=os.getenv("TWILIO_WHATSAPP_FROM", "").strip(),
        whatsapp_cloud_access_token=os.getenv("WHATSAPP_CLOUD_ACCESS_TOKEN", "").strip(),
        whatsapp_phone_number_id=os.getenv("WHATSAPP_PHONE_NUMBER_ID", "").strip(),
        alert_mode=mode,
        data_dir=data_path,
    )


def bbox_center(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
    """Return (center_lat, center_lon) for a (min_lon, min_lat, max_lon, max_lat) bbox."""
    min_lon, min_lat, max_lon, max_lat = bbox
    return ((min_lat + max_lat) / 2.0, (min_lon + max_lon) / 2.0)


def bbox_to_geojson_polygon(bbox: Tuple[float, float, float, float]) -> Dict[str, object]:
    """Convert (min_lon, min_lat, max_lon, max_lat) into a GeoJSON Polygon dict."""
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
