"""Module H1: QA-Filtered Sentinel-5P vs. OpenAQ Calibration (Linear Regression vs. Random Forest)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
except ImportError:  # pragma: no cover - fallback only if sklearn not yet installed
    RandomForestRegressor = None  # type: ignore[assignment]
    LinearRegression = None  # type: ignore[assignment]


@dataclass(frozen=True)
class CalibrationModelBenchmark:
    model_name: str
    n_samples: int
    r2: float
    pearson_r: float
    spearman_rho: float
    rmse_ug_m3: float
    mae_ug_m3: float
    mean_bias_ug_m3: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def filter_s5p_qa(
    s5p_df: pd.DataFrame,
    min_qa_value: float = 0.75,
    max_cloud_fraction: float = 0.20,
) -> pd.DataFrame:
    """Enforce Sentinel-5P pixel quality filters (qa_value >= 0.75, cloud_fraction < 0.2)."""
    df = s5p_df.copy()
    if "qa_value" in df.columns:
        df = df[pd.to_numeric(df["qa_value"], errors="coerce").fillna(0.0) >= min_qa_value]
    if "cloud_fraction" in df.columns:
        df = df[pd.to_numeric(df["cloud_fraction"], errors="coerce").fillna(1.0) < max_cloud_fraction]
    return df.reset_index(drop=True)


def _eval_preds(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> CalibrationModelBenchmark:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
    r_val = float(stats.pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-9 else 0.0
    rho_val = float(stats.spearmanr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-9 else 0.0

    return CalibrationModelBenchmark(
        model_name=name,
        n_samples=int(len(y_true)),
        r2=round(r2, 4),
        pearson_r=round(r_val, 4),
        spearman_rho=round(rho_val, 4),
        rmse_ug_m3=round(rmse, 3),
        mae_ug_m3=round(mae, 3),
        mean_bias_ug_m3=round(bias, 3),
    )


def compare_calibration_models(
    s5p_df: pd.DataFrame,
    openaq_df: pd.DataFrame,
    min_qa_value: float = 0.75,
    max_cloud_fraction: float = 0.20,
    random_state: int = 42,
) -> List[CalibrationModelBenchmark]:
    """Compare QA-filtered Linear Regression vs. Random Forest calibration models."""
    qa_df = filter_s5p_qa(s5p_df, min_qa_value=min_qa_value, max_cloud_fraction=max_cloud_fraction)
    if qa_df.empty or openaq_df.empty:
        return []

    merged = pd.merge(
        qa_df,
        openaq_df[["date", "no2_ug_m3"]].dropna(),
        on="date",
        how="inner",
    ).sort_values("date").reset_index(drop=True)

    if len(merged) < 6:
        return []

    feature_cols = [c for c in ("no2_mol_m2", "aer_ai", "so2_mol_m2", "o3_mol_m2") if c in merged.columns]
    x_lin = merged[["no2_mol_m2"]].to_numpy(dtype=float) * 1e4
    x_rf = merged[feature_cols].to_numpy(dtype=float)
    y = merged["no2_ug_m3"].to_numpy(dtype=float)

    split = max(4, int(len(merged) * 0.7))
    if split >= len(merged):
        split = len(merged) - 2

    x_tr_l, x_te_l = x_lin[:split], x_lin[split:]
    x_tr_r, x_te_r = x_rf[:split], x_rf[split:]
    y_tr, y_te = y[:split], y[split:]

    # 1. Linear Regression
    if LinearRegression is not None:
        lin = LinearRegression()
        lin.fit(x_tr_l, y_tr)
        pred_lin = lin.predict(x_te_l)
    else:  # pragma: no cover
        slope, intercept, *_ = stats.linregress(x_tr_l.ravel(), y_tr)
        pred_lin = slope * x_te_l.ravel() + intercept

    # 2. Random Forest Regressor
    if RandomForestRegressor is not None:
        rf = RandomForestRegressor(n_estimators=80, max_depth=6, random_state=random_state)
        rf.fit(x_tr_r, y_tr)
        pred_rf = rf.predict(x_te_r)
    else:  # pragma: no cover
        x_aug = np.column_stack([np.ones(len(x_tr_r)), x_tr_r])
        beta, *_ = np.linalg.lstsq(x_aug, y_tr, rcond=None)
        pred_rf = np.column_stack([np.ones(len(x_te_r)), x_te_r]) @ beta

    return [
        _eval_preds("QA-Filtered Linear Regression", y_te, pred_lin),
        _eval_preds("QA-Filtered Random Forest", y_te, pred_rf),
    ]
