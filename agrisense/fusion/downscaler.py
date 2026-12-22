"""F2: Field-scale exposure downscaler with uncertainty intervals & leave-one-station-out CV."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from agrisense.provenance import ProvenanceMeta


@dataclass(frozen=True)
class DownscaledExposure:
    estimate_ug_m3: float
    ci_90_low_ug_m3: float
    ci_90_high_ug_m3: float
    cloud_gap_confidence: float  # [0, 1]
    provenance: ProvenanceMeta

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["provenance"] = self.provenance.to_dict()
        return d


@dataclass(frozen=True)
class BaselineCVMetrics:
    model_name: str
    rmse: float
    mae: float
    r2: float
    coverage_90: float


def _build_design_matrix(df: pd.DataFrame) -> np.ndarray:
    no2_scaled = pd.to_numeric(df["no2_mol_m2"], errors="coerce").fillna(5e-5).to_numpy() * 1e4
    wind = pd.to_numeric(df.get("wind_speed_ms", 2.5), errors="coerce").fillna(2.5).to_numpy()
    pblh = pd.to_numeric(df.get("pblh_m", 650.0), errors="coerce").fillna(650.0).to_numpy() / 1000.0
    built = pd.to_numeric(df.get("built_up_pct", 20.0), errors="coerce").fillna(20.0).to_numpy() / 100.0
    return np.column_stack([np.ones(len(df)), no2_scaled, wind, pblh, built])


def fit_ridge_downscaler(train_df: pd.DataFrame, alpha: float = 1.0) -> Tuple[np.ndarray, float]:
    """Fit closed-form L2-regularized linear downscaler predicting ground NO2 (ug/m3)."""
    x = _build_design_matrix(train_df)
    y = pd.to_numeric(train_df["ground_no2_ug_m3"], errors="coerce").to_numpy()
    reg = alpha * np.eye(x.shape[1])
    reg[0, 0] = 0.0  # do not penalize intercept
    beta = np.linalg.solve(x.T @ x + reg, x.T @ y)
    residuals = y - (x @ beta)
    sigma = float(np.std(residuals, ddof=max(1, min(len(y) - 1, x.shape[1])))) if len(y) > x.shape[1] else 5.0
    return beta, max(2.0, sigma)


def predict_downscaled_exposure(
    beta: np.ndarray,
    sigma: float,
    no2_mol_m2: float | None,
    wind_speed_ms: float = 2.5,
    pblh_m: float = 650.0,
    built_up_pct: float = 20.0,
    cloud_fraction: float = 0.1,
    is_satellite_available: bool = True,
) -> DownscaledExposure:
    """Predict field-scale surface NO2 with 90% prediction interval & cloud-gap confidence."""
    eff_no2 = float(no2_mol_m2) if (no2_mol_m2 is not None and is_satellite_available) else 4.5e-5
    row = pd.DataFrame(
        {
            "no2_mol_m2": [eff_no2],
            "wind_speed_ms": [wind_speed_ms],
            "pblh_m": [pblh_m],
            "built_up_pct": [built_up_pct],
        }
    )
    x = _build_design_matrix(row)
    pred = float(max(2.0, (x @ beta)[0]))

    # Widen interval smoothly as cloud/gap uncertainty rises
    cloud_clamped = float(np.clip(cloud_fraction, 0.0, 1.0))
    gap_mult = (1.0 + 0.8 * cloud_clamped) * (1.0 if is_satellite_available else 1.45)
    half_90 = 1.645 * sigma * gap_mult
    conf = round(float(np.clip((1.0 - 0.55 * cloud_clamped) * (1.0 if is_satellite_available else 0.45), 0.1, 0.95)), 2)

    prov_tag = "satellite-modelled" if is_satellite_available else "inferred"
    conf_label = "high" if conf >= 0.75 else ("medium" if conf >= 0.45 else "low")
    meta = ProvenanceMeta(
        provenance=prov_tag,
        confidence=conf_label,
        freshness="fresh" if is_satellite_available else "stale",
        source_name="Ridge S5P+Met+WorldCover Downscaler",
        note=f"Cloud fraction={cloud_clamped:.2f}",
    )

    return DownscaledExposure(
        estimate_ug_m3=round(pred, 2),
        ci_90_low_ug_m3=round(max(0.0, pred - half_90), 2),
        ci_90_high_ug_m3=round(pred + half_90, 2),
        cloud_gap_confidence=conf,
        provenance=meta,
    )


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, low: np.ndarray, high: np.ndarray) -> Tuple[float, float, float, float]:
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
    cov = float(np.mean((y_true >= low) & (y_true <= high)))
    return round(rmse, 3), round(mae, 3), round(r2, 4), round(cov, 3)


def evaluate_loso_cv(df: pd.DataFrame) -> List[BaselineCVMetrics]:
    """Run Leave-One-Station-Out CV comparing Downscaler vs Raw-S5P, Nearest-Station, and IDW."""
    required = {"station_id", "date", "lat", "lon", "no2_mol_m2", "ground_no2_ug_m3"}
    if not required.issubset(df.columns) or df["station_id"].nunique() < 2:
        raise ValueError("DataFrame requires >=2 stations with station_id, date, lat, lon, no2_mol_m2, ground_no2_ug_m3.")

    stations = sorted(df["station_id"].unique())
    preds_model, lows_model, highs_model = [], [], []
    preds_raw, preds_nearest, preds_idw, trues = [], [], [], []

    for held_out in stations:
        train = df[df["station_id"] != held_out].copy()
        test = df[df["station_id"] == held_out].copy()
        beta, sigma = fit_ridge_downscaler(train, alpha=1.0)

        # Raw S5P simple linear scale baseline
        slope = float(np.cov(train["no2_mol_m2"], train["ground_no2_ug_m3"])[0, 1] / max(1e-18, np.var(train["no2_mol_m2"])))
        intercept = float(train["ground_no2_ug_m3"].mean() - slope * train["no2_mol_m2"].mean())

        for _, row in test.iterrows():
            d_est = predict_downscaled_exposure(
                beta,
                sigma,
                no2_mol_m2=float(row["no2_mol_m2"]),
                wind_speed_ms=float(row.get("wind_speed_ms", 2.5)),
                pblh_m=float(row.get("pblh_m", 650.0)),
                built_up_pct=float(row.get("built_up_pct", 20.0)),
                cloud_fraction=float(row.get("cloud_fraction", 0.1)),
            )
            preds_model.append(d_est.estimate_ug_m3)
            lows_model.append(d_est.ci_90_low_ug_m3)
            highs_model.append(d_est.ci_90_high_ug_m3)

            preds_raw.append(max(0.0, slope * float(row["no2_mol_m2"]) + intercept))

            same_day = train[train["date"] == row["date"]]
            if same_day.empty:
                same_day = train
            dists = np.hypot(same_day["lat"].to_numpy() - float(row["lat"]), same_day["lon"].to_numpy() - float(row["lon"]))
            dists = np.maximum(dists, 1e-4)
            nearest_idx = int(np.argmin(dists))
            preds_nearest.append(float(same_day.iloc[nearest_idx]["ground_no2_ug_m3"]))
            weights = 1.0 / (dists ** 2)
            preds_idw.append(float(np.sum(weights * same_day["ground_no2_ug_m3"].to_numpy()) / np.sum(weights)))
            trues.append(float(row["ground_no2_ug_m3"]))

    y = np.array(trues)
    results: List[BaselineCVMetrics] = []
    for name, p_arr, l_arr, h_arr in [
        ("AgriSense Ridge Downscaler", np.array(preds_model), np.array(lows_model), np.array(highs_model)),
        ("Baseline: Raw S5P Linear", np.array(preds_raw), np.array(preds_raw) - 8.0, np.array(preds_raw) + 8.0),
        ("Baseline: Nearest Station", np.array(preds_nearest), np.array(preds_nearest) - 8.0, np.array(preds_nearest) + 8.0),
        ("Baseline: IDW Spatial", np.array(preds_idw), np.array(preds_idw) - 8.0, np.array(preds_idw) + 8.0),
    ]:
        rmse, mae, r2, cov = _regression_metrics(y, p_arr, l_arr, h_arr)
        results.append(BaselineCVMetrics(name, rmse, mae, r2, cov))
    return results
