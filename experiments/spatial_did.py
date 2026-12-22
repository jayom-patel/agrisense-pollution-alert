"""Module H3: Upwind vs. Downwind Spatial Difference-in-Differences (DiD) Quasi-Experiment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class SpatialDiDResult:
    n_treated_parcels: int
    n_control_parcels: int
    treated_pre_mean: float
    treated_post_mean: float
    control_pre_mean: float
    control_post_mean: float
    did_estimate: float
    std_error: float
    t_stat: float
    p_value: float
    significant_at_05: bool

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def generate_synthetic_did_panel(n_pairs: int = 12, seed: int = 42) -> pd.DataFrame:
    """Generate paired downwind (exposed) vs. upwind (control) Haveli parcel panel."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_pairs):
        # Matched baseline vigor per pair
        pair_base = 0.46 + rng.normal(0.0, 0.015)
        # Seasonal trend affecting both upwind & downwind equally (-0.008)
        seasonal_shift = -0.008
        # Plume phytotoxicity effect hitting downwind treated parcels (-0.075 NDRE)
        plume_effect = -0.075 + rng.normal(0.0, 0.012)

        # Control (upwind)
        rows.append({"pair_id": i, "parcel_id": f"UP-{i:02d}", "treated": 0, "post": 0, "ndre": round(pair_base + rng.normal(0, 0.008), 4)})
        rows.append({"pair_id": i, "parcel_id": f"UP-{i:02d}", "treated": 0, "post": 1, "ndre": round(pair_base + seasonal_shift + rng.normal(0, 0.008), 4)})
        # Treated (downwind)
        rows.append({"pair_id": i, "parcel_id": f"DN-{i:02d}", "treated": 1, "post": 0, "ndre": round(pair_base + rng.normal(0, 0.008), 4)})
        rows.append({"pair_id": i, "parcel_id": f"DN-{i:02d}", "treated": 1, "post": 1, "ndre": round(pair_base + seasonal_shift + plume_effect, 4)})
    return pd.DataFrame(rows)


def compute_spatial_did(panel_df: pd.DataFrame, outcome_col: str = "ndre") -> SpatialDiDResult:
    """Estimate Difference-in-Differences (DiD) effect with OLS standard errors and p-value."""
    required = {"treated", "post", outcome_col}
    if not required.issubset(panel_df.columns):
        raise ValueError(f"Panel missing required columns: {required - set(panel_df.columns)}")

    df = panel_df.copy()
    df["interaction"] = df["treated"].astype(float) * df["post"].astype(float)

    t_pre = df[(df["treated"] == 1) & (df["post"] == 0)][outcome_col].to_numpy(dtype=float)
    t_post = df[(df["treated"] == 1) & (df["post"] == 1)][outcome_col].to_numpy(dtype=float)
    c_pre = df[(df["treated"] == 0) & (df["post"] == 0)][outcome_col].to_numpy(dtype=float)
    c_post = df[(df["treated"] == 0) & (df["post"] == 1)][outcome_col].to_numpy(dtype=float)

    # OLS DiD: y = b0 + b1*treated + b2*post + b3*(treated*post)
    x = np.column_stack(
        [
            np.ones(len(df)),
            df["treated"].to_numpy(dtype=float),
            df["post"].to_numpy(dtype=float),
            df["interaction"].to_numpy(dtype=float),
        ]
    )
    y = df[outcome_col].to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - (x @ beta)
    dof = max(1, len(y) - x.shape[1])
    s2 = float(np.sum(resid ** 2) / dof)
    cov_b = s2 * np.linalg.inv(x.T @ x)
    se = float(np.sqrt(max(1e-12, cov_b[3, 3])))
    did_est = float(beta[3])
    t_stat = did_est / se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=dof))

    return SpatialDiDResult(
        n_treated_parcels=int(len(t_post)),
        n_control_parcels=int(len(c_post)),
        treated_pre_mean=round(float(np.mean(t_pre)), 4),
        treated_post_mean=round(float(np.mean(t_post)), 4),
        control_pre_mean=round(float(np.mean(c_pre)), 4),
        control_post_mean=round(float(np.mean(c_post)), 4),
        did_estimate=round(did_est, 4),
        std_error=round(se, 4),
        t_stat=round(t_stat, 3),
        p_value=round(p_val, 6),
        significant_at_05=p_val < 0.05,
    )
