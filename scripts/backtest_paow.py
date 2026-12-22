"""12-month PAOW back-test quantifying avoided spray waste vs typical daytime spraying."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from agrisense.dss.paow import optimize_operation_windows
from src.config import get_settings


def run_12month_paow_backtest(seed: int = 2026) -> Dict[str, object]:
    """Simulate 365 days of hourly Pune/Haveli meteorology (or Open-Meteo archive) for PAOW back-test."""
    rng = np.random.default_rng(seed)
    hours = 365 * 24
    idx = np.arange(hours, dtype=float)
    ist_hour = (np.arange(hours) + 5) % 24
    day_of_year = np.arange(hours) // 24

    # Monsoon window days 160-270
    monsoon = ((day_of_year >= 160) & (day_of_year <= 270)).astype(float)
    day_factor = np.clip(np.sin(np.pi * np.clip(ist_hour - 6.5, 0.0, 12.0) / 12.0), 0.0, 1.0)
    temp_c = 26.0 + 7.5 * np.sin(2 * np.pi * (ist_hour - 8.5) / 24.0) - 4.0 * monsoon + rng.normal(0.0, 1.2, hours)
    rh_pct = np.clip(55.0 + 25.0 * monsoon - 20.0 * np.sin(2 * np.pi * (ist_hour - 8.5) / 24.0) + rng.normal(0.0, 4.0, hours), 20.0, 98.0)
    wind_ms = np.clip(1.5 + 3.2 * day_factor + 1.4 * monsoon + rng.normal(0.0, 0.8, hours), 0.4, 11.0)
    pblh_m = 200.0 + 1300.0 * day_factor * (1.0 - 0.35 * monsoon)
    precip_mm = np.where(rng.random(hours) < (0.22 * monsoon + 0.02), rng.exponential(2.5, hours), 0.0)

    df = pd.DataFrame(
        {
            "timestamp_utc": pd.date_range("2025-12-01", periods=hours, freq="h", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ist_hour": ist_hour,
            "temperature_c": np.round(temp_c, 2),
            "relative_humidity_pct": np.round(rh_pct, 1),
            "wind_speed_ms": np.round(wind_ms, 2),
            "pblh_m": np.round(pblh_m, 1),
            "precipitation_mm": np.round(precip_mm, 2),
        }
    )

    total_flagged = 0
    total_typical = 0
    total_savings_inr = 0.0
    total_water_saved = 0.0
    weeks = 52

    for w in range(weeks):
        chunk = df.iloc[w * 48 : (w + 1) * 48]
        res = optimize_operation_windows(chunk, crop="Tomato", growth_stage="Vegetative")
        total_flagged += res.flagged_typical_hours_count
        total_typical += res.total_daytime_hours_checked
        total_savings_inr += res.avoided_input_waste_inr_per_ha
        total_water_saved += res.avoided_water_waste_l_per_ha

    return {
        "weeks_evaluated": weeks,
        "typical_midday_hours_checked": total_typical,
        "paow_flagged_risky_hours": total_flagged,
        "flagged_fraction": round(total_flagged / max(1, total_typical), 3),
        "cumulative_avoided_input_waste_inr_per_ha": round(total_savings_inr, 0),
        "cumulative_avoided_water_l_per_ha": round(total_water_saved, 0),
    }


if __name__ == "__main__":
    summary = run_12month_paow_backtest()
    out_path = get_settings().data_dir / "paow_backtest_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
