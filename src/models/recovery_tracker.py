"""Module F3: 3-Year Phenology Baseline Z-Score & Post-Alert Recovery Tracker (7/14/21d)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PhenologyAnomalyResult:
    iso_week: int
    current_ndvi: float
    current_ndre: float
    baseline_3yr_mean_ndvi: float
    baseline_3yr_std_ndvi: float
    baseline_3yr_mean_ndre: float
    baseline_3yr_std_ndre: float
    ndvi_zscore: float
    ndre_zscore: float
    is_natural_senescence: bool
    interpretation: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RecoveryCheckpoint:
    horizon_days: int
    target_date: str
    observed_ndre: Optional[float]
    recovery_pct: Optional[float]


@dataclass(frozen=True)
class PostAlertRecoveryResult:
    alert_date: str
    pre_plume_baseline_ndre: float
    trough_ndre: float
    checkpoints: List[RecoveryCheckpoint]
    trajectory_df: pd.DataFrame
    summary: str

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["trajectory_df"] = self.trajectory_df.to_dict(orient="records")
        return d


def _synthetic_3yr_weekly_baseline(iso_week: int) -> tuple[float, float, float, float]:
    """Deterministic Haveli 3-year weekly phenology baseline (Kharif/Rabi/Summer cycle)."""
    # Peak vigor around weeks 38-45 (post-monsoon) and weeks 4-10 (Rabi), harvest dip around 16-22
    phase = 2.0 * np.pi * (iso_week - 40) / 52.0
    mean_ndvi = float(0.56 + 0.10 * np.cos(phase))
    std_ndvi = 0.055
    mean_ndre = float(0.42 + 0.08 * np.cos(phase))
    std_ndre = 0.045
    return round(mean_ndvi, 4), std_ndvi, round(mean_ndre, 4), std_ndre


def compute_3yr_phenology_zscore(
    s2_df: pd.DataFrame,
    historical_3yr_df: Optional[pd.DataFrame] = None,
) -> PhenologyAnomalyResult:
    """Compute Seasonal Anomaly Z-Score against a 3-year same-week baseline."""
    if s2_df.empty:
        return PhenologyAnomalyResult(
            iso_week=1,
            current_ndvi=0.0,
            current_ndre=0.0,
            baseline_3yr_mean_ndvi=0.55,
            baseline_3yr_std_ndvi=0.05,
            baseline_3yr_mean_ndre=0.40,
            baseline_3yr_std_ndre=0.04,
            ndvi_zscore=0.0,
            ndre_zscore=0.0,
            is_natural_senescence=False,
            interpretation="No Sentinel-2 observations available for 3-year phenology comparison.",
        )

    df = s2_df.sort_values("date").reset_index(drop=True)
    latest = df.iloc[-1]
    dt = pd.to_datetime(latest["date"])
    iso_week = int(dt.isocalendar().week)
    cur_ndvi = float(latest["ndvi"])
    cur_ndre = float(latest.get("ndre", cur_ndvi * 0.72))

    if historical_3yr_df is not None and not historical_3yr_df.empty:
        hist = historical_3yr_df.copy()
        hist["iso_week"] = pd.to_datetime(hist["date"]).dt.isocalendar().week.astype(int)
        same_wk = hist[(hist["iso_week"] - iso_week).abs() <= 1]
        if len(same_wk) >= 3:
            mean_ndvi = float(same_wk["ndvi"].mean())
            std_ndvi = max(0.025, float(same_wk["ndvi"].std(ddof=1)))
            mean_ndre = float(same_wk["ndre"].mean()) if "ndre" in same_wk.columns else mean_ndvi * 0.75
            std_ndre = max(0.02, float(same_wk["ndre"].std(ddof=1))) if "ndre" in same_wk.columns else 0.045
        else:
            mean_ndvi, std_ndvi, mean_ndre, std_ndre = _synthetic_3yr_weekly_baseline(iso_week)
    else:
        mean_ndvi, std_ndvi, mean_ndre, std_ndre = _synthetic_3yr_weekly_baseline(iso_week)

    z_ndvi = round((cur_ndvi - mean_ndvi) / std_ndvi, 2)
    z_ndre = round((cur_ndre - mean_ndre) / std_ndre, 2)

    # If current NDVI/NDRE sits within normal 3-year seasonal envelope (Z >= -1.2), drop is natural senescence
    natural_senescence = (z_ndvi >= -1.2) and (z_ndre >= -1.2)
    if z_ndre < -1.5:
        interp = (
            f"Abnormal negative chlorophyll anomaly (Week {iso_week}: NDRE Z={z_ndre:+.2f} vs 3-yr baseline "
            f"{mean_ndre:.3f}) — unlikely to be natural senescence."
        )
    else:
        interp = (
            f"Within 3-year seasonal norm for Week {iso_week} (NDVI Z={z_ndvi:+.2f}, NDRE Z={z_ndre:+.2f}); "
            "protects against false alarms during natural senescence or harvest."
        )

    return PhenologyAnomalyResult(
        iso_week=iso_week,
        current_ndvi=round(cur_ndvi, 4),
        current_ndre=round(cur_ndre, 4),
        baseline_3yr_mean_ndvi=round(mean_ndvi, 4),
        baseline_3yr_std_ndvi=round(std_ndvi, 4),
        baseline_3yr_mean_ndre=round(mean_ndre, 4),
        baseline_3yr_std_ndre=round(std_ndre, 4),
        ndvi_zscore=z_ndvi,
        ndre_zscore=z_ndre,
        is_natural_senescence=natural_senescence,
        interpretation=interp,
    )


def compute_post_alert_recovery(
    s2_df: pd.DataFrame,
    alert_date: Optional[str] = None,
) -> PostAlertRecoveryResult:
    """Compute 7-day, 14-day, and 21-day Recovery % relative to pre-plume baseline NDRE."""
    if s2_df.empty or "ndre" not in s2_df.columns:
        return PostAlertRecoveryResult(
            alert_date=alert_date or "",
            pre_plume_baseline_ndre=0.0,
            trough_ndre=0.0,
            checkpoints=[],
            trajectory_df=pd.DataFrame(),
            summary="Insufficient NDRE history for post-alert recovery tracking.",
        )

    df = s2_df.copy()
    df["dt"] = pd.to_datetime(df["date"])
    df = df.sort_values("dt").reset_index(drop=True)

    if alert_date:
        a_dt = pd.to_datetime(alert_date)
    else:
        # Anchor default alert 21 days before end (or midpoint) so 7/14/21d checkpoints populate
        a_dt = df["dt"].iloc[max(0, len(df) - 22)]

    pre = df[df["dt"] <= a_dt].tail(7)
    pre_base = float(pre["ndre"].mean()) if not pre.empty else float(df["ndre"].iloc[0])

    post = df[df["dt"] >= a_dt].copy()
    trough = float(post["ndre"].min()) if not post.empty else pre_base
    drop_mag = max(0.02, pre_base - trough)

    if not post.empty:
        post["days_post_alert"] = (post["dt"] - a_dt).dt.days
        post["recovery_pct"] = np.round(
            np.clip(100.0 * (post["ndre"] - trough) / drop_mag, 0.0, 120.0),
            1,
        )
    else:
        post["days_post_alert"] = []
        post["recovery_pct"] = []

    checkpoints: List[RecoveryCheckpoint] = []
    for horizon in (7, 14, 21):
        target_dt = a_dt + pd.Timedelta(days=horizon)
        near = df[(df["dt"] >= target_dt - pd.Timedelta(days=2)) & (df["dt"] <= target_dt + pd.Timedelta(days=2))]
        if not near.empty:
            obs_ndre = round(float(near["ndre"].mean()), 4)
            rec_pct = round(float(np.clip(100.0 * (obs_ndre - trough) / drop_mag, 0.0, 120.0)), 1)
        else:
            obs_ndre = None
            rec_pct = None
        checkpoints.append(
            RecoveryCheckpoint(
                horizon_days=horizon,
                target_date=target_dt.strftime("%Y-%m-%d"),
                observed_ndre=obs_ndre,
                recovery_pct=rec_pct,
            )
        )

    traj_cols = ["date", "days_post_alert", "ndre", "recovery_pct"] + (["source"] if "source" in post.columns else [])
    traj_df = post[traj_cols].reset_index(drop=True) if not post.empty else pd.DataFrame(columns=traj_cols)
    avail = [f"{c.horizon_days}d: {c.recovery_pct:.0f}%" for c in checkpoints if c.recovery_pct is not None]
    summary = (
        f"Recovery from {a_dt.strftime('%Y-%m-%d')} alert (pre-plume NDRE={pre_base:.3f}, trough={trough:.3f}): "
        + (", ".join(avail) if avail else "awaiting 7-day post-plume pass.")
    )

    return PostAlertRecoveryResult(
        alert_date=a_dt.strftime("%Y-%m-%d"),
        pre_plume_baseline_ndre=round(pre_base, 4),
        trough_ndre=round(trough, 4),
        checkpoints=checkpoints,
        trajectory_df=traj_df,
        summary=summary,
    )
