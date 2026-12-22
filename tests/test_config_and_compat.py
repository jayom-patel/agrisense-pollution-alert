"""Tests for configuration, secret-free settings, CSV compatibility, and calibration."""

from __future__ import annotations

import pandas as pd

from src.config import ROOT_DIR, SUPPORTED_CROPS, get_settings
from src.ingestion.csv_compat import normalize_dataframe, read_haveli_csv, write_haveli_csv
from src.models.calibration import calibrate_satellite_to_ground


def test_settings_have_no_hardcoded_api_keys(monkeypatch):
    monkeypatch.delenv("OPENAQ_API_KEY", raising=False)
    monkeypatch.delenv("TWILIO_ACCOUNT_SID", raising=False)
    monkeypatch.delenv("TWILIO_AUTH_TOKEN", raising=False)
    s = get_settings()
    assert s.gee_project_id == "agriculture-alert-system"
    assert s.openaq_api_key == ""
    assert s.twilio_account_sid == ""
    assert s.alert_mode == "dry_run"
    assert len(SUPPORTED_CROPS) == 6
    assert (ROOT_DIR / ".env.example").exists()


def test_csv_compat_normalizes_legacy_aliases(tmp_path):
    legacy_df = pd.DataFrame(
        {
            "timestamp": ["2026-11-01", "2026-11-02"],
            "latitude": [18.52, 18.52],
            "longitude": [73.90, 73.90],
            "tropospheric_NO2_column_number_density": [4.5e-5, 9.2e-5],
            "absorbing_aerosol_index": [0.4, 1.3],
        }
    )
    csv_path = tmp_path / "haveli_sentinel5p_no2.csv"
    write_haveli_csv(legacy_df, csv_path)

    loaded, prov = read_haveli_csv(csv_path, kind="s5p")
    assert prov == "cached"
    assert {"date", "lat", "lon", "no2_mol_m2", "aer_ai"}.issubset(set(loaded.columns))
    assert len(loaded) == 2


def test_calibration_correlates_column_and_ground_proxy(synthetic_haveli_data):
    s5p_df = synthetic_haveli_data["s5p"]
    openaq_df = synthetic_haveli_data["openaq"]
    res = calibrate_satellite_to_ground(s5p_df, openaq_df)
    assert res.n_samples == 45
    assert res.pearson_r > 0.70
    assert res.pearson_p < 0.01
    assert "mol/m^2" in res.unit_disclaimer
    assert "ug/m^3" in res.unit_disclaimer
