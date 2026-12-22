"""Reproduce paper tables and metrics deterministically (F1 sensitivity, F2 LOSO-CV, F3 PAOW back-test)."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from agrisense.fusion.downscaler import evaluate_loso_cv
from agrisense.fusion.pw_cpsi import run_stage_weight_sensitivity
from scripts.backtest_paow import run_12month_paow_backtest
from src.config import get_settings
from src.ingestion.csv_compat import generate_synthetic_haveli_datasets


def reproduce_all(output_path: Path | None = None) -> Dict[str, object]:
    settings = get_settings()
    out_file = output_path or (settings.data_dir / "paper_reproduction_summary.json")

    # 1. F2 LOSO-CV benchmark across 5 synthetic Haveli/Pune monitoring stations
    rng = np.random.default_rng(101)
    station_rows = []
    stations = [
        ("STN-SHIVAJINAGAR", 18.530, 73.847, 55.0),
        ("STN-HADAPSAR", 18.508, 73.926, 42.0),
        ("STN-BHOSARI", 18.629, 73.841, 68.0),
        ("STN-URULI", 18.475, 74.065, 16.0),
        ("STN-NANDED", 18.450, 73.795, 22.0),
    ]
    for d in range(30):
        dt = f"2026-11-{d + 1:02d}"
        regional_wave = 4.5e-5 + 4.0e-5 * np.sin(2 * np.pi * d / 15.0)
        for sid, slat, slon, built in stations:
            s5p = max(1.5e-5, regional_wave + 1.5e-5 * (built / 70.0) + rng.normal(0.0, 4e-6))
            wind = float(np.clip(2.6 + rng.normal(0.0, 0.7), 0.7, 6.0))
            pblh = float(np.clip(680.0 + rng.normal(0.0, 150.0), 220.0, 1400.0))
            # Physical synthetic ground relationship
            ground = max(
                5.0,
                8.0 + 3.8e5 * s5p - 2.2 * wind - 0.012 * pblh + 0.25 * built + rng.normal(0.0, 3.0),
            )
            station_rows.append(
                {
                    "station_id": sid,
                    "date": dt,
                    "lat": slat,
                    "lon": slon,
                    "no2_mol_m2": s5p,
                    "wind_speed_ms": wind,
                    "pblh_m": pblh,
                    "built_up_pct": built,
                    "cloud_fraction": 0.12,
                    "ground_no2_ug_m3": ground,
                }
            )
    loso_metrics = [asdict(m) for m in evaluate_loso_cv(pd.DataFrame(station_rows))]

    # 2. F1 stage-weight sensitivity
    s5p_df = generate_synthetic_haveli_datasets(days=30, seed=42)["s5p"]
    f1_sens = run_stage_weight_sensitivity(s5p_df, crop="Grapes", growth_stage="Flowering/Pollination")

    # 3. F3 12-month PAOW back-test
    paow_bt = run_12month_paow_backtest(seed=2026)

    payload: Dict[str, object] = {
        "f2_loso_cv": loso_metrics,
        "f1_stage_weight_sensitivity": f1_sens,
        "f3_paow_12month_backtest": paow_bt,
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = reproduce_all()
    print(json.dumps(res, indent=2))
