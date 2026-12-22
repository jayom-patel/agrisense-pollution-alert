"""Tests for Module C: Disentangled Crop Stress Attribution (Pollution vs. Drought)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.models.stress_disentangler import disentangle_crop_stress


def test_pollution_lagged_ndre_drop_classified_as_phytotoxicity():
    days = 40
    start = date(2026, 10, 20)
    dates = [(start + timedelta(days=i)).isoformat() for i in range(days)]
    t = np.arange(days, dtype=float)

    vsurs = 22.0 + 62.0 * np.exp(-0.5 * ((t - 26.0) / 2.0) ** 2)
    lag6 = np.roll(vsurs - 22.0, 6)
    lag6[:6] = 0.0

    ndre = 0.48 - 0.0022 * lag6
    ndmi = np.full(days, 0.34)  # Canopy moisture stable
    ndvi = 0.65 - 0.0010 * lag6

    s2_df = pd.DataFrame({"date": dates, "ndvi": ndvi, "ndre": ndre, "ndmi": ndmi})
    poll_df = pd.DataFrame({"date": dates, "vsurs_score": vsurs})

    res = disentangle_crop_stress(s2_df, poll_df, pollution_col="vsurs_score")
    assert res.classification == "High-Probability Pollution-Induced Phytotoxicity"
    assert 4 <= res.optimal_lag_days <= 9
    assert res.lag_correlation_r > 0.70
    assert res.pollution_share_pct > res.moisture_share_pct


def test_drought_ndmi_drop_first_prevents_false_pollution_alarm():
    days = 40
    start = date(2026, 10, 20)
    dates = [(start + timedelta(days=i)).isoformat() for i in range(days)]
    t = np.arange(days, dtype=float)

    # Flat/low pollution, strong early moisture drop
    vsurs = 20.0 + 3.0 * np.sin(t / 3.0)
    drought = np.clip((t - 18.0) / 14.0, 0.0, 1.0)
    ndmi = 0.36 - 0.14 * drought
    ndre = 0.46 - 0.03 * np.clip((t - 28.0) / 10.0, 0.0, 1.0)
    ndvi = 0.64 - 0.09 * drought

    s2_df = pd.DataFrame({"date": dates, "ndvi": ndvi, "ndre": ndre, "ndmi": ndmi})
    poll_df = pd.DataFrame({"date": dates, "vsurs_score": vsurs})

    res = disentangle_crop_stress(s2_df, poll_df, pollution_col="vsurs_score")
    assert res.classification == "Water/Moisture Stress"
    assert res.moisture_share_pct > res.pollution_share_pct
