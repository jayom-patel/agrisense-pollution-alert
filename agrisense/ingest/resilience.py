"""Resilience utilities: structured logging, retries with backoff, unit normalization, and staleness."""

from __future__ import annotations

import logging
import time
from datetime import date, datetime, timedelta, timezone
from typing import Callable, Optional, Tuple, TypeVar


T = TypeVar("T")

MOLAR_MASS_G_MOL = {
    "no2": 46.0055,
    "so2": 64.066,
    "o3": 48.0,
    "co": 28.01,
}


def get_logger(name: str = "agrisense") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def retry_with_backoff(
    fn: Callable[[], T],
    retries: int = 3,
    base_delay_s: float = 0.4,
    logger: Optional[logging.Logger] = None,
) -> T:
    """Execute fn with exponential backoff; raises the final exception if all attempts fail."""
    log = logger or get_logger("agrisense.retry")
    last_exc: Optional[Exception] = None
    for attempt in range(max(1, retries)):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < retries - 1:
                delay = base_delay_s * (2 ** attempt)
                log.warning("Attempt %d/%d failed (%s); retrying in %.2fs", attempt + 1, retries, exc, delay)
                time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def rolling_date_window(days: int = 45, end_date: Optional[date] = None) -> Tuple[date, date]:
    """Return date-relative [start_date, end_date] inclusive window (never hard-coded study dates)."""
    end_dt = end_date or datetime.now(timezone.utc).date()
    start_dt = end_dt - timedelta(days=max(1, days - 1))
    return start_dt, end_dt


def is_series_stale(latest_date_str: Optional[str], max_age_days: int = 3, today: Optional[date] = None) -> Tuple[bool, Optional[int]]:
    """Determine if the latest observation date is stale relative to today."""
    if not latest_date_str:
        return True, None
    try:
        latest_dt = datetime.strptime(str(latest_date_str)[:10], "%Y-%m-%d").date()
    except ValueError:
        return True, None
    ref = today or datetime.now(timezone.utc).date()
    age = (ref - latest_dt).days
    return age > max_age_days, age


def normalize_aq_unit(
    value: float,
    unit: str,
    parameter: str,
    temp_c: float = 25.0,
    pressure_atm: float = 1.0,
) -> Tuple[float, str]:
    """Normalize OpenAQ gas/particulate concentrations to ug/m3.

    Uses ideal gas molar volume at (temp_c, pressure_atm) for ppm/ppb gases.
    """
    u = (unit or "ug/m3").strip().lower().replace("µ", "u").replace("³", "3")
    p = parameter.strip().lower().replace(".", "")
    if u in {"ug/m3", "ug/m^3", "mcg/m3", ""}:
        return float(value), "ug/m3"
    if u == "mg/m3":
        return float(value) * 1000.0, "ug/m3"

    molar_mass = MOLAR_MASS_G_MOL.get(p)
    if molar_mass is None:
        return float(value), u

    # Molar volume in liters: V = R*T/P = 0.082057 * (temp_c + 273.15) / pressure_atm
    molar_vol_l = 0.082057 * (temp_c + 273.15) / max(0.5, pressure_atm)
    if u == "ppm":
        # 1 ppm = (M / molar_vol_l) mg/m3 = (M / molar_vol_l) * 1000 ug/m3
        return float(value) * (molar_mass / molar_vol_l) * 1000.0, "ug/m3"
    if u == "ppb":
        return float(value) * (molar_mass / molar_vol_l), "ug/m3"
    return float(value), u
