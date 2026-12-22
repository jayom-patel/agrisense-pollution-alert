"""Tests for Module B: Crop-Specific Virtual Stomatal Flux & Phytotoxicity Index (VSURS)."""

from __future__ import annotations

from src.models.stomatal_risk_engine import (
    compute_stomatal_conductance_proxy,
    compute_vpd_kpa,
    compute_vsurs,
    score_daily_vsurs_series,
)


def test_vpd_and_stomatal_conductance_physics():
    # Higher temp & lower RH increases VPD
    vpd_humid = compute_vpd_kpa(24.0, 75.0)
    vpd_dry = compute_vpd_kpa(36.0, 25.0)
    assert vpd_dry > vpd_humid > 0.0

    # Midday optimal conditions have higher g_s than midnight or extreme VPD stress
    gs_midday, _ = compute_stomatal_conductance_proxy(26.0, 60.0, ist_hour=11, crop="Tomato")
    gs_night, _ = compute_stomatal_conductance_proxy(22.0, 70.0, ist_hour=23, crop="Tomato")
    gs_extreme_dry, _ = compute_stomatal_conductance_proxy(37.5, 18.0, ist_hour=13, crop="Tomato")

    assert 0.0 <= gs_night < gs_midday <= 1.0
    assert gs_extreme_dry < gs_midday


def test_vsurs_bounds_and_stage_sensitivity():
    res_flower = compute_vsurs(
        no2_mol_m2=1.4e-4,
        so2_mol_m2=5.0e-4,
        o3_mol_m2=0.145,
        aer_ai=1.6,
        temp_c=26.0,
        relative_humidity_pct=55.0,
        ist_hour=11,
        crop="Tomato",
        growth_stage="Flowering/Pollination",
    )
    res_maturity = compute_vsurs(
        no2_mol_m2=1.4e-4,
        so2_mol_m2=5.0e-4,
        o3_mol_m2=0.145,
        aer_ai=1.6,
        temp_c=26.0,
        relative_humidity_pct=55.0,
        ist_hour=11,
        crop="Tomato",
        growth_stage="Fruiting/Maturity",
    )

    assert 0.0 <= res_flower.vsurs_score <= 100.0
    assert res_flower.vsurs_score > res_maturity.vsurs_score
    assert res_flower.risk_tier in {"Moderate", "High", "Severe"}


def test_score_daily_vsurs_series(synthetic_haveli_data):
    daily = score_daily_vsurs_series(synthetic_haveli_data["s5p"], crop="Grapes", growth_stage="Flowering/Pollination")
    assert len(daily) == 45
    assert daily["vsurs_score"].between(0.0, 100.0).all()
