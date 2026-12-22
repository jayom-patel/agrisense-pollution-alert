"""Trend-correlation calibration between OpenAQ surface ug/m^3 and Sentinel-5P mol/m^2."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class CalibrationResult:
    n_samples: int
    pearson_r: float
    pearson_p: float
    spearman_rho: float
    spearman_p: float
    slope_ug_per_mol: float
    intercept_ug_m3: float
    rmse_ug_m3: float
    station_name: str
    proxy_distance_km: float
    unit_disclaimer: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def calibrate_satellite_to_ground(
    s5p_df: pd.DataFrame,
    openaq_df: pd.DataFrame,
    s5p_col: str = "no2_mol_m2",
    ground_col: str = "no2_ug_m3",
) -> CalibrationResult:
    """Align Sentinel-5P column density (mol/m^2) with OpenAQ surface concentration (ug/m^3).

    Uses date-matched trend correlation and ordinary least squares without conflating physical units.
    """
    if s5p_df.empty or openaq_df.empty or s5p_col not in s5p_df.columns or ground_col not in openaq_df.columns:
        return CalibrationResult(
            n_samples=0,
            pearson_r=0.0,
            pearson_p=1.0,
            spearman_rho=0.0,
            spearman_p=1.0,
            slope_ug_per_mol=0.0,
            intercept_ug_m3=0.0,
            rmse_ug_m3=0.0,
            station_name="Unavailable",
            proxy_distance_km=25.0,
            unit_disclaimer=(
                "Sentinel-5P measures tropospheric column density (mol/m^2) while OpenAQ reports "
                "near-surface concentration (ug/m^3) from a regional Pune proxy station (<=25 km)."
            ),
        )

    merged = pd.merge(
        s5p_df[["date", s5p_col]].dropna(),
        openaq_df[["date", ground_col] + [c for c in ("station_name", "distance_km") if c in openaq_df.columns]].dropna(subset=[ground_col]),
        on="date",
        how="inner",
    )

    if len(merged) < 3 or merged[s5p_col].nunique() < 2 or merged[ground_col].nunique() < 2:
        dist = float(merged["distance_km"].min()) if "distance_km" in merged.columns and not merged.empty else 25.0
        station = str(merged["station_name"].iloc[0]) if "station_name" in merged.columns and not merged.empty else "Pune Regional Proxy"
        return CalibrationResult(
            n_samples=int(len(merged)),
            pearson_r=0.0,
            pearson_p=1.0,
            spearman_rho=0.0,
            spearman_p=1.0,
            slope_ug_per_mol=0.0,
            intercept_ug_m3=float(merged[ground_col].mean()) if not merged.empty else 0.0,
            rmse_ug_m3=0.0,
            station_name=station,
            proxy_distance_km=round(dist, 2),
            unit_disclaimer=(
                f"Insufficient overlapping variance (n={len(merged)}). Sentinel-5P column density (mol/m^2) "
                f"and OpenAQ surface proxy (ug/m^3, ~{dist:.1f} km away) remain in distinct physical units."
            ),
        )

    x = merged[s5p_col].to_numpy(dtype=float)
    y = merged[ground_col].to_numpy(dtype=float)

    r_val, p_val = stats.pearsonr(x, y)
    rho_val, sp_p = stats.spearmanr(x, y)
    lin = stats.linregress(x, y)
    y_pred = lin.slope * x + lin.intercept
    rmse = float(np.sqrt(np.mean((y - y_pred) ** 2)))

    station = str(merged["station_name"].iloc[0]) if "station_name" in merged.columns else "Pune Regional Proxy"
    dist = float(merged["distance_km"].min()) if "distance_km" in merged.columns else 16.4

    disclaimer = (
        f"Regional Proxy Disclaimer: '{station}' lies ~{dist:.1f} km from the target parcel (25 km Pune search radius). "
        "Sentinel-5P measures vertical tropospheric column density (mol/m^2), whereas OpenAQ measures point surface "
        "concentration (ug/m^3); calibration aligns temporal trends via linear regression rather than direct unit equivalence."
    )

    return CalibrationResult(
        n_samples=int(len(merged)),
        pearson_r=round(float(r_val), 4),
        pearson_p=float(p_val),
        spearman_rho=round(float(rho_val), 4),
        spearman_p=float(sp_p),
        slope_ug_per_mol=float(lin.slope),
        intercept_ug_m3=round(float(lin.intercept), 3),
        rmse_ug_m3=round(rmse, 3),
        station_name=station,
        proxy_distance_km=round(dist, 2),
        unit_disclaimer=disclaimer,
    )
