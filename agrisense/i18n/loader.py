"""Externalized YAML i18n loader with strict cross-language key-parity verification."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, Set

import yaml

from src.config import ROOT_DIR


I18N_DIR = ROOT_DIR / "i18n"
SUPPORTED_LANGUAGES = ("en", "hi", "mr")


@lru_cache(maxsize=8)
def load_locale(lang: str) -> Dict[str, str]:
    """Load locale strings from i18n/<lang>.yaml, defaulting to English."""
    code = lang.strip().lower()
    if code not in SUPPORTED_LANGUAGES:
        code = "en"
    path = I18N_DIR / f"{code}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    strings = data.get("strings") or {}
    return {str(k): str(v) for k, v in strings.items()}


def check_i18n_key_parity() -> Dict[str, Set[str]]:
    """Return missing keys per language relative to the union of all locale keys."""
    all_locales = {code: set(load_locale(code).keys()) for code in SUPPORTED_LANGUAGES}
    union_keys: Set[str] = set().union(*all_locales.values())
    return {code: union_keys - keys for code, keys in all_locales.items() if union_keys - keys}
