"""Loader and schema validator for YAML rules-as-data tables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import yaml

from src.config import ROOT_DIR


RULES_DIR = ROOT_DIR / "rules"


def _validate_rule_metadata(obj: Any, path_str: str) -> None:
    if isinstance(obj, dict):
        if "source" in obj or "reviewed_by" in obj:
            if not obj.get("source") or not obj.get("reviewed_by"):
                raise ValueError(f"Rule section '{path_str}' must declare non-empty 'source' and 'reviewed_by'.")


@lru_cache(maxsize=4)
def load_yaml_rules(filename: str) -> Dict[str, Any]:
    """Load and validate a YAML rules table from rules/."""
    path = RULES_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing rules file: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    meta = data.get("metadata") or {}
    if not meta.get("source") or not meta.get("reviewed_by"):
        raise ValueError(f"{filename} metadata must define 'source' and 'reviewed_by'.")
    for key, val in data.items():
        if isinstance(val, dict):
            for sub_k, sub_v in val.items():
                _validate_rule_metadata(sub_v, f"{filename}:{key}.{sub_k}")
    return data


def get_crop_rules() -> Dict[str, Any]:
    return load_yaml_rules("crops_and_stages.yaml")


def get_threshold_rules() -> Dict[str, Any]:
    return load_yaml_rules("thresholds.yaml")
