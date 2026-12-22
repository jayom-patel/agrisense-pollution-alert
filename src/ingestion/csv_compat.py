"""Backward-compatible reader/writer & synthetic seeder for haveli_*.csv datasets."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import HAVELI_BBOX, bbox_center, get_settings


DATE_ALIASES: Tuple[str, ...] = ("date", "timestamp", "datetime", "time", "Date", "Timestamp")
LAT_ALIASES: Tuple[str, ...] = ("lat", "latitude", "Lat", "Latitude")
LON_ALIASES: Tuple[str, ...] = ("lon", "lng", "longitude", "Lon", "Longitude")

S5P_COLUMN_ALIASES: Dict[str, str] = {
    "no2": "no2_mol_m2",
    "NO2": "no2_mol_m2",
    "no2_column": "no2_mol_m2",
    "tropospheric_NO2_column_number_density": "no2_mol_m2",
    "so2": "so2_mol_m2",
    "SO2": "so2_mol_m2",
    "SO2_column_number_density": "so2_mol_m2",
    "o3": "o3_mol_m2",
    "O3": "o3_mol_m2",
    "O3_column_number_density": "o3_mol_m2",
    "aerosol_index": "aer_ai",
    "AER_AI": "aer_ai",
    "absorbing_aerosol_index": "aer_ai",
}

S2_COLUMN_ALIASES: Dict[str, str] = {
    "NDVI": "ndvi",
    "ndvi_mean": "ndvi",
    "NDRE": "ndre",
    "ndre_mean": "ndre",
    "NDMI": "ndmi",
    "ndmi_mean": "ndmi",
}

OPENAQ_COLUMN_ALIASES: Dict[str, str] = {
    "no2": "no2_ug_m3",
    "NO2_ug_m3": "no2_ug_m3",
    "pm25": "pm25_ug_m3",
    "PM25": "pm25_ug_m3",
    "pm10": "pm10_ug_m3",
    "so2": "so2_ug_m3",
    "o3": "o3_ug_m3",
}


def _rename_first_match(df: pd.DataFrame, candidates: Sequence[str], target: str) -> pd.DataFrame:
    if target in df.columns:
        return df
    for col in candidates:
        if col in df.columns:
            return df.rename(columns={col: target})
    return df


def normalize_dataframe(df: pd.DataFrame, kind: str = "generic") -> pd.DataFrame:
    """Normalize date, coordinate, and domain-metric column names without mutating input."""
    out = df.copy()
    out = _rename_first_match(out, DATE_ALIASES, "date")
    out = _rename_first_match(out, LAT_ALIASES, "lat")
    out = _rename_first_match(out, LON_ALIASES, "lon")

    alias_map: Dict[str, str] = {}
    if kind in {"s5p", "sentinel5p", "generic"}:
        alias_map.update(S5P_COLUMN_ALIASES)
    if kind in {"s2", "sentinel2", "generic"}:
        alias_map.update(S2_COLUMN_ALIASES)
    if kind in {"openaq", "generic"}:
        alias_map.update(OPENAQ_COLUMN_ALIASES)

    renames = {
        src_col: dst_col
        for src_col, dst_col in alias_map.items()
        if src_col in out.columns and dst_col not in out.columns
    }
    if renames:
        out = out.rename(columns=renames)

    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        out = out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    return out


def read_haveli_csv(
    path: Path | str,
    kind: str = "generic",
    fallback_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, str]:
    """Read a haveli_*.csv file with column normalization and optional fallback."""
    csv_path = Path(path)
    if csv_path.exists() and csv_path.stat().st_size > 0:
        raw = pd.read_csv(csv_path)
        return normalize_dataframe(raw, kind=kind), "cached"
    if fallback_df is not None:
        return normalize_dataframe(fallback_df, kind=kind), "synthetic"
    return pd.DataFrame(), "missing"


def write_haveli_csv(df: pd.DataFrame, path: Path | str) -> Path:
    """Write a DataFrame to disk, creating parent directories cleanly."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path


def generate_synthetic_haveli_datasets(
    days: int = 45,
    end_date: Optional[date] = None,
    bbox: Tuple[float, float, float, float] = HAVELI_BBOX,
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """Generate deterministic, physically realistic Haveli datasets for offline runs/tests."""
    rng = np.random.default_rng(seed)
    end_dt = end_date or date.today()
    dates = [(end_dt - timedelta(days=days - 1 - i)).isoformat() for i in range(days)]
    t = np.arange(days, dtype=float)
    lat, lon = bbox_center(bbox)

    # Simulate an industrial/biomass pollution episode peaking around days 30-35
    episode_1 = np.exp(-0.5 * ((t - 15.0) / 2.2) ** 2)
    episode_2 = np.exp(-0.5 * ((t - 33.0) / 2.5) ** 2)
    plume_signal = 0.55 * episode_1 + 1.15 * episode_2

    no2_col = np.clip(
        4.2e-5 + 1.15e-4 * plume_signal + rng.normal(0.0, 7.5e-6, size=days),
        1.5e-5,
        2.8e-4,
    )
    so2_col = np.clip(
        1.4e-4 + 4.8e-4 * plume_signal + rng.normal(0.0, 2.5e-5, size=days),
        4.0e-5,
        1.1e-3,
    )
    o3_col = np.clip(
        0.122 + 0.024 * plume_signal + 0.004 * np.sin(2 * np.pi * t / 14.0) + rng.normal(0.0, 0.002, size=days),
        0.105,
        0.175,
    )
    aer_ai = np.clip(
        0.35 + 1.65 * plume_signal + rng.normal(0.0, 0.14, size=days),
        -0.3,
        3.5,
    )

    s5p_df = pd.DataFrame(
        {
            "date": dates,
            "lat": lat,
            "lon": lon,
            "no2_mol_m2": np.round(no2_col, 8),
            "so2_mol_m2": np.round(so2_col, 8),
            "o3_mol_m2": np.round(o3_col, 6),
            "aer_ai": np.round(aer_ai, 4),
            "provenance": "synthetic",
        }
    )

    # Ground proxy (OpenAQ 25km around Pune): correlated trend in ug/m^3
    openaq_no2 = np.clip(
        16.0 + 3.2e5 * (no2_col - 4.2e-5) + rng.normal(0.0, 3.2, size=days),
        8.0,
        115.0,
    )
    openaq_pm25 = np.clip(
        24.0 + 28.0 * aer_ai + rng.normal(0.0, 4.5, size=days),
        10.0,
        180.0,
    )
    openaq_df = pd.DataFrame(
        {
            "date": dates,
            "station_name": "Pune-Karve/Shivajinagar Proxy",
            "distance_km": 16.4,
            "no2_ug_m3": np.round(openaq_no2, 2),
            "pm25_ug_m3": np.round(openaq_pm25, 2),
            "provenance": "synthetic",
        }
    )

    # Sentinel-2 vegetation indices: lagged NDRE chlorosis ~5 days after episode_2 while NDMI stays stable
    lag_5 = np.roll(plume_signal, 5)
    lag_5[:5] = 0.0
    ndmi = np.clip(0.32 + 0.015 * np.sin(2 * np.pi * t / 30.0) + rng.normal(0.0, 0.008, size=days), 0.10, 0.65)
    ndre = np.clip(0.46 - 0.11 * lag_5 + rng.normal(0.0, 0.007, size=days), 0.15, 0.70)
    ndvi = np.clip(0.64 - 0.06 * lag_5 + 0.12 * (ndmi - 0.32) + rng.normal(0.0, 0.008, size=days), 0.20, 0.85)

    s2_df = pd.DataFrame(
        {
            "date": dates,
            "lat": lat,
            "lon": lon,
            "ndvi": np.round(ndvi, 4),
            "ndre": np.round(ndre, 4),
            "ndmi": np.round(ndmi, 4),
            "cloud_pct": np.round(np.clip(rng.normal(8.0, 5.0, size=days), 0.0, 28.0), 1),
            "provenance": "synthetic",
        }
    )

    # Backward-compatible severity score summary
    severity = np.clip(100.0 * (no2_col / 2.2e-4 * 0.5 + aer_ai / 3.0 * 0.5), 0.0, 100.0)
    severity_df = pd.DataFrame(
        {
            "date": dates,
            "no2_mol_m2": s5p_df["no2_mol_m2"],
            "aer_ai": s5p_df["aer_ai"],
            "ndvi": s2_df["ndvi"],
            "severity_score": np.round(severity, 2),
        }
    )

    return {
        "s5p": s5p_df,
        "s2": s2_df,
        "openaq": openaq_df,
        "severity": severity_df,
    }


def ensure_haveli_seed_csvs(data_dir: Optional[Path | str] = None) -> Dict[str, Path]:
    """Create default backward-compatible haveli_*.csv files in data_dir if absent."""
    target_dir = Path(data_dir) if data_dir is not None else get_settings().data_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    datasets = generate_synthetic_haveli_datasets()

    file_map = {
        "s5p": target_dir / "haveli_sentinel5p_no2.csv",
        "s2": target_dir / "haveli_sentinel2_ndvi.csv",
        "openaq": target_dir / "haveli_openaq_ground.csv",
        "severity": target_dir / "haveli_severity_scores.csv",
    }
    for key, out_path in file_map.items():
        if not out_path.exists():
            write_haveli_csv(datasets[key], out_path)
    return file_map
