"""Module F4: Farmer Ground-Truth Check-In, Leaf Photo ExG/Yellowing Analysis & Validation Metrics."""

from __future__ import annotations

import io
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from src.config import get_settings


OBSERVATION_TYPES = ("No Damage", "Dust/Spotting", "Chlorosis/Yellowing")


@dataclass(frozen=True)
class LeafPhotoMetrics:
    excess_green_index: float
    yellowing_pct: float
    width_px: int
    height_px: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class GroundTruthValidationMetrics:
    total_reports: int
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    precision: float
    recall: float
    false_alarm_rate: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def analyze_leaf_photo_bytes(photo_bytes: bytes) -> LeafPhotoMetrics:
    """Compute Excess Green Index (ExG) and Yellowing % locally from uploaded leaf photo bytes."""
    with Image.open(io.BytesIO(photo_bytes)) as img:
        rgb = img.convert("RGB")
        # Downscale large smartphone uploads for fast deterministic pixel statistics
        rgb.thumbnail((512, 512))
        arr = np.asarray(rgb, dtype=np.float32) / 255.0

    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]

    # Normalized Excess Green Index: ExG = 2*G - R - B
    exg = float(np.mean(2.0 * g - r - b))
    # Yellowing heuristic: high R & G with suppressed B
    yellow_mask = (r > 0.42) & (g > 0.42) & (b < 0.36) & ((r + g - 2.0 * b) > 0.35)
    yellow_pct = round(100.0 * float(np.mean(yellow_mask)), 2)

    return LeafPhotoMetrics(
        excess_green_index=round(exg, 4),
        yellowing_pct=yellow_pct,
        width_px=int(arr.shape[1]),
        height_px=int(arr.shape[0]),
    )


def submit_farmer_ground_truth(
    parcel_name: str,
    crop: str,
    observation: str,
    precaution_applied: str,
    system_predicted_alert: bool,
    photo_bytes: Optional[bytes] = None,
    feedback_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Append a farmer ground-truth observation to data/farmer_feedback.json."""
    target = feedback_path or (get_settings().data_dir / "farmer_feedback.json")
    target.parent.mkdir(parents=True, exist_ok=True)

    existing: List[Dict[str, Any]] = []
    if target.exists() and target.stat().st_size > 0:
        try:
            loaded = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                existing = loaded
        except Exception:
            existing = []

    photo_stats = analyze_leaf_photo_bytes(photo_bytes).to_dict() if photo_bytes else None
    entry: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parcel_name": parcel_name,
        "crop": crop,
        "observation": observation if observation in OBSERVATION_TYPES else "No Damage",
        "damage_confirmed": observation in {"Dust/Spotting", "Chlorosis/Yellowing"},
        "precaution_applied": precaution_applied,
        "system_predicted_alert": bool(system_predicted_alert),
        "photo_analysis": photo_stats,
    }
    existing.append(entry)
    target.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    return entry


def load_farmer_ground_truth(feedback_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    target = feedback_path or (get_settings().data_dir / "farmer_feedback.json")
    if not target.exists() or target.stat().st_size == 0:
        return []
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def compute_ground_truth_metrics(feedback_path: Optional[Path] = None) -> GroundTruthValidationMetrics:
    """Compute Precision, Recall, and False Alarm Rate from farmer ground-truth confirmations."""
    records = load_farmer_ground_truth(feedback_path)
    tp = fp = fn = tn = 0
    for rec in records:
        pred = bool(rec.get("system_predicted_alert", False))
        actual = bool(rec.get("damage_confirmed", False))
        if pred and actual:
            tp += 1
        elif pred and not actual:
            fp += 1
        elif not pred and actual:
            fn += 1
        else:
            tn += 1

    precision = tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / max(1, tp + fn) if (tp + fn) > 0 else 0.0
    far = fp / max(1, fp + tn) if (fp + tn) > 0 else 0.0

    return GroundTruthValidationMetrics(
        total_reports=len(records),
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        true_negatives=tn,
        precision=round(precision, 3),
        recall=round(recall, 3),
        false_alarm_rate=round(far, 3),
    )
