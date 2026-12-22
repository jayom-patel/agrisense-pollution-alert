"""Module H2: Data Confidence Score (0-100%) & 95% Bootstrap Confidence Interval for VSURS."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict

import numpy as np


@dataclass(frozen=True)
class UncertaintyResult:
    vsurs_point_estimate: float
    data_confidence_pct: float  # [0, 100]
    ci_95_low: float
    ci_95_high: float
    cloud_penalty_pct: float
    revisit_lag_penalty_pct: float
    sar_gap_penalty_pct: float
    distance_decay_factor: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def compute_vsurs_uncertainty(
    vsurs_score: float,
    cloud_cover_pct: float = 10.0,
    satellite_revisit_lag_days: float = 2.0,
    sar_gap_fill_ratio: float = 0.0,
    openaq_distance_km: float = 16.4,
    n_bootstrap: int = 400,
    seed: int = 42,
) -> UncertaintyResult:
    """Compute Data Confidence Score (0-100%) and 95% Bootstrap CI for a VSURS estimate."""
    cloud = float(np.clip(cloud_cover_pct, 0.0, 100.0))
    lag = max(0.0, float(satellite_revisit_lag_days))
    sar_ratio = float(np.clip(sar_gap_fill_ratio, 0.0, 1.0))
    dist_km = max(0.0, float(openaq_distance_km))

    # Penalty components
    cloud_pen = min(35.0, 0.35 * cloud)
    lag_pen = min(25.0, max(0.0, lag - 1.0) * 3.5)
    sar_pen = 18.0 * sar_ratio
    dist_decay = math.exp(-dist_km / 40.0)  # smooth decay across regional OpenAQ radius

    raw_conf = (100.0 - cloud_pen - lag_pen - sar_pen) * (0.65 + 0.35 * dist_decay)
    conf_pct = round(float(np.clip(raw_conf, 5.0, 99.0)), 1)

    # Bootstrap CI around VSURS score with dispersion scaled inversely to data confidence
    uncertainty_sd = max(1.8, (100.0 - conf_pct) * 0.22)
    rng = np.random.default_rng(seed)
    samples = np.clip(rng.normal(loc=float(vsurs_score), scale=uncertainty_sd, size=n_bootstrap), 0.0, 100.0)
    ci_low = round(float(np.percentile(samples, 2.5)), 2)
    ci_high = round(float(np.percentile(samples, 97.5)), 2)

    return UncertaintyResult(
        vsurs_point_estimate=round(float(vsurs_score), 2),
        data_confidence_pct=conf_pct,
        ci_95_low=ci_low,
        ci_95_high=ci_high,
        cloud_penalty_pct=round(cloud_pen, 1),
        revisit_lag_penalty_pct=round(lag_pen, 1),
        sar_gap_penalty_pct=round(sar_pen, 1),
        distance_decay_factor=round(dist_decay, 3),
    )
