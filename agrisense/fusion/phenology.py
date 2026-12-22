"""Sentinel-2 NDVI phenology growth-stage estimator with explicit farmer override."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PhenologyStageEstimate:
    estimated_stage: str
    effective_stage: str
    is_farmer_override: bool
    latest_ndvi: Optional[float]
    ndvi_slope_14d: float
    confidence: str
    provenance: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def estimate_growth_stage_from_ndvi(
    s2_df: pd.DataFrame,
    farmer_override_stage: Optional[str] = None,
) -> PhenologyStageEstimate:
    """Infer crop growth stage from Sentinel-2 NDVI level & 14-day slope (inferred)."""
    if s2_df.empty or "ndvi" not in s2_df.columns:
        eff = farmer_override_stage or "Vegetative"
        return PhenologyStageEstimate(
            estimated_stage="Unknown",
            effective_stage=eff,
            is_farmer_override=farmer_override_stage is not None,
            latest_ndvi=None,
            ndvi_slope_14d=0.0,
            confidence="unknown",
            provenance="inferred",
        )

    sub = s2_df.sort_values("date").tail(14).copy()
    ndvi_vals = pd.to_numeric(sub["ndvi"], errors="coerce").dropna().to_numpy(dtype=float)
    if len(ndvi_vals) == 0:
        eff = farmer_override_stage or "Vegetative"
        return PhenologyStageEstimate("Unknown", eff, farmer_override_stage is not None, None, 0.0, "unknown", "inferred")

    latest = float(ndvi_vals[-1])
    slope = float(ndvi_vals[-1] - ndvi_vals[0]) / max(1, len(ndvi_vals) - 1)

    if latest < 0.30:
        inferred = "Seedling"
    elif slope > 0.004 and latest < 0.58:
        inferred = "Vegetative"
    elif latest >= 0.58 and abs(slope) <= 0.005:
        inferred = "Flowering/Pollination"
    elif slope < -0.004 and latest >= 0.42:
        inferred = "Fruiting/Maturity"
    else:
        inferred = "Maturity/Harvest"

    eff = farmer_override_stage if farmer_override_stage else inferred
    return PhenologyStageEstimate(
        estimated_stage=inferred,
        effective_stage=eff,
        is_farmer_override=bool(farmer_override_stage),
        latest_ndvi=round(latest, 4),
        ndvi_slope_14d=round(slope, 5),
        confidence="medium" if len(ndvi_vals) >= 5 else "low",
        provenance="inferred",
    )
