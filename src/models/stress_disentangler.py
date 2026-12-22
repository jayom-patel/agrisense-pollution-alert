"""Module C: Time-Lagged NDRE vs NDMI Crop Stress Disentanglement Engine (Pollution vs. Drought)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class StressAttributionResult:
    classification: str
    confidence_pct: float
    optimal_lag_days: int
    lag_correlation_r: float
    lag_p_value: float
    ndre_anomaly_delta: float
    ndmi_anomaly_delta: float
    ndvi_anomaly_delta: float
    pollution_share_pct: float
    moisture_share_pct: float
    baseline_share_pct: float
    explanation: str
    lag_profile_df: pd.DataFrame
    aligned_series_df: pd.DataFrame

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["lag_profile_df"] = self.lag_profile_df.to_dict(orient="records")
        d["aligned_series_df"] = self.aligned_series_df.to_dict(orient="records")
        return d


def disentangle_crop_stress(
    s2_df: pd.DataFrame,
    pollution_df: pd.DataFrame,
    pollution_col: str = "vsurs_score",
    min_lag_days: int = 3,
    max_lag_days: int = 14,
) -> StressAttributionResult:
    """Separate pollution-induced chlorophyll loss (NDRE) from water/drought stress (NDMI).

    Evaluates lagged cross-correlation (t-3 to t-14 days) between pollution/VSURS spikes and
    subsequent NDRE vs NDMI anomalies relative to each index's healthy upper-quartile baseline.
    """
    if s2_df.empty or pollution_df.empty:
        empty_df = pd.DataFrame()
        return StressAttributionResult(
            classification="Insufficient Data",
            confidence_pct=0.0,
            optimal_lag_days=min_lag_days,
            lag_correlation_r=0.0,
            lag_p_value=1.0,
            ndre_anomaly_delta=0.0,
            ndmi_anomaly_delta=0.0,
            ndvi_anomaly_delta=0.0,
            pollution_share_pct=0.0,
            moisture_share_pct=0.0,
            baseline_share_pct=100.0,
            explanation="Insufficient Sentinel-2 or pollution history to perform lagged stress attribution.",
            lag_profile_df=empty_df,
            aligned_series_df=empty_df,
        )

    s2 = s2_df.copy()
    poll = pollution_df.copy()
    s2["date"] = pd.to_datetime(s2["date"])
    poll["date"] = pd.to_datetime(poll["date"])

    p_col = pollution_col if pollution_col in poll.columns else (
        "no2_mol_m2" if "no2_mol_m2" in poll.columns else "ambient_index"
    )
    merged = pd.merge(
        poll[["date", p_col]].groupby("date", as_index=False).mean(),
        s2[["date", "ndvi", "ndre", "ndmi"]].groupby("date", as_index=False).mean(),
        on="date",
        how="outer",
    ).sort_values("date").reset_index(drop=True)

    # Interpolate sparse Sentinel-2 revisits onto daily grid for lag testing
    for col in ("ndvi", "ndre", "ndmi", p_col):
        merged[col] = pd.to_numeric(merged[col], errors="coerce").interpolate(method="linear").bfill().ffill()

    # Healthy baseline = 75th percentile of earlier/full series (robust to short stress dips)
    base_ndre = float(np.nanpercentile(merged["ndre"], 75))
    base_ndmi = float(np.nanpercentile(merged["ndmi"], 75))
    base_ndvi = float(np.nanpercentile(merged["ndvi"], 75))

    merged["delta_ndre"] = merged["ndre"] - base_ndre
    merged["delta_ndmi"] = merged["ndmi"] - base_ndmi
    merged["delta_ndvi"] = merged["ndvi"] - base_ndvi
    merged["ndre_loss"] = -merged["delta_ndre"]
    merged["ndmi_loss"] = -merged["delta_ndmi"]

    # Lag scan t-3 to t-14 days
    lag_rows: List[Dict[str, object]] = []
    best_lag = min_lag_days
    best_r = -1.0
    best_p = 1.0

    for lag in range(min_lag_days, max_lag_days + 1):
        shifted = merged[p_col].shift(lag)
        valid = shifted.notna() & merged["ndre_loss"].notna()
        if int(valid.sum()) >= 6 and shifted[valid].nunique() > 1 and merged.loc[valid, "ndre_loss"].nunique() > 1:
            r_ndre, p_ndre = stats.pearsonr(shifted[valid], merged.loc[valid, "ndre_loss"])
        else:
            r_ndre, p_ndre = 0.0, 1.0

        if int(valid.sum()) >= 6 and shifted[valid].nunique() > 1 and merged.loc[valid, "ndmi_loss"].nunique() > 1:
            r_ndmi, _ = stats.pearsonr(shifted[valid], merged.loc[valid, "ndmi_loss"])
        else:
            r_ndmi = 0.0

        r_ndre = float(0.0 if np.isnan(r_ndre) else r_ndre)
        p_ndre = float(1.0 if np.isnan(p_ndre) else p_ndre)
        r_ndmi = float(0.0 if np.isnan(r_ndmi) else r_ndmi)

        lag_rows.append(
            {
                "lag_days": lag,
                "r_pollution_vs_ndre_loss": round(r_ndre, 4),
                "p_value_ndre": round(p_ndre, 5),
                "r_pollution_vs_ndmi_loss": round(r_ndmi, 4),
            }
        )
        if r_ndre > best_r:
            best_r = r_ndre
            best_p = p_ndre
            best_lag = lag

    if best_r < -0.9:
        best_r = 0.0

    # Evaluate recent anomaly window (last 7 days) and onset ordering
    tail = merged.tail(min(7, len(merged)))
    recent_ndre_delta = float(tail["delta_ndre"].min())  # most negative anomaly
    recent_ndmi_delta = float(tail["delta_ndmi"].min())
    recent_ndvi_delta = float(tail["delta_ndvi"].min())

    ndre_drop = max(0.0, -recent_ndre_delta)
    ndmi_drop = max(0.0, -recent_ndmi_delta)

    # First day each index shows meaningful stress (> 0.04 drop below 75th-percentile baseline)
    ndre_stress_idx = merged.index[merged["delta_ndre"] <= -0.04].min()
    ndmi_stress_idx = merged.index[merged["delta_ndmi"] <= -0.04].min()
    ndmi_dropped_first = (
        pd.notna(ndmi_stress_idx)
        and (pd.isna(ndre_stress_idx) or int(ndmi_stress_idx) < int(ndre_stress_idx))
    )

    # Attribution decision rules
    if ndmi_drop >= 0.045 and (ndmi_dropped_first or best_r < 0.35):
        if ndre_drop >= 0.05 and best_r >= 0.45:
            classification = "Compound Stress (Pollution + Moisture Deficit)"
            poll_raw = ndre_drop * max(0.4, best_r)
            moist_raw = ndmi_drop
            base_raw = 0.02
            conf = min(92.0, 58.0 + 30.0 * best_r + 120.0 * ndmi_drop)
            explanation = (
                f"Both canopy moisture (NDMI delta {recent_ndmi_delta:+.3f}) and Red-Edge chlorophyll "
                f"(NDRE delta {recent_ndre_delta:+.3f}, lag r={best_r:.2f} at t-{best_lag}d) show significant decline."
            )
        else:
            classification = "Water/Moisture Stress"
            poll_raw = max(0.005, ndre_drop * max(0.0, best_r) * 0.4)
            moist_raw = ndmi_drop * 1.4
            base_raw = 0.015
            conf = min(95.0, 62.0 + 320.0 * ndmi_drop)
            explanation = (
                f"NDMI dropped first/strongly (delta {recent_ndmi_delta:+.3f}) while lagged pollution-to-NDRE "
                f"correlation is weak/secondary (r={best_r:.2f} at t-{best_lag}d). Stress is driven by moisture deficit, "
                "preventing a false pollution alarm."
            )
    elif ndre_drop >= 0.035 and best_r >= 0.40 and ndmi_drop < 0.04:
        classification = "High-Probability Pollution-Induced Phytotoxicity"
        poll_raw = ndre_drop * (0.8 + best_r)
        moist_raw = max(0.005, ndmi_drop * 0.5)
        base_raw = 0.015
        conf = min(96.0, 55.0 + 35.0 * best_r + 150.0 * ndre_drop)
        explanation = (
            f"Red-Edge chlorophyll (NDRE delta {recent_ndre_delta:+.3f}) declined strongly {best_lag} days after "
            f"pollution/VSURS peaks (r={best_r:.2f}, p={best_p:.4f}) while canopy moisture remained stable "
            f"(NDMI delta {recent_ndmi_delta:+.3f}), confirming phytotoxic foliar stress."
        )
    elif ndre_drop >= 0.045 and ndmi_drop >= 0.045:
        classification = "Compound Stress (Pollution + Moisture Deficit)"
        poll_raw = ndre_drop * 0.8
        moist_raw = ndmi_drop * 0.8
        base_raw = 0.02
        conf = 74.0
        explanation = (
            f"Concurrent NDRE ({recent_ndre_delta:+.3f}) and NDMI ({recent_ndmi_delta:+.3f}) decline indicates "
            "overlapping moisture and atmospheric stress."
        )
    else:
        classification = "Healthy / Baseline Variability"
        poll_raw = max(0.005, ndre_drop * max(0.0, best_r))
        moist_raw = max(0.005, ndmi_drop)
        base_raw = 0.06
        conf = 82.0
        explanation = (
            f"NDRE ({recent_ndre_delta:+.3f}) and NDMI ({recent_ndmi_delta:+.3f}) remain within normal baseline variance."
        )

    total_raw = max(1e-6, poll_raw + moist_raw + base_raw)
    poll_pct = round(100.0 * poll_raw / total_raw, 1)
    moist_pct = round(100.0 * moist_raw / total_raw, 1)
    base_pct = round(max(0.0, 100.0 - poll_pct - moist_pct), 1)

    aligned_out = merged[
        ["date", p_col, "ndvi", "ndre", "ndmi", "delta_ndvi", "delta_ndre", "delta_ndmi"]
    ].copy()
    aligned_out["date"] = aligned_out["date"].dt.strftime("%Y-%m-%d")

    return StressAttributionResult(
        classification=classification,
        confidence_pct=round(float(conf), 1),
        optimal_lag_days=int(best_lag),
        lag_correlation_r=round(float(best_r), 4),
        lag_p_value=round(float(best_p), 5),
        ndre_anomaly_delta=round(recent_ndre_delta, 4),
        ndmi_anomaly_delta=round(recent_ndmi_delta, 4),
        ndvi_anomaly_delta=round(recent_ndvi_delta, 4),
        pollution_share_pct=poll_pct,
        moisture_share_pct=moist_pct,
        baseline_share_pct=base_pct,
        explanation=explanation,
        lag_profile_df=pd.DataFrame(lag_rows),
        aligned_series_df=aligned_out,
    )
