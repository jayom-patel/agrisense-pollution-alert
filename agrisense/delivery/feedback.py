"""F7-lite: DPDP-compliant Farmer Feedback Loop, Photo Metadata & Adaptive Alert-Budget Control."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

from src.config import get_settings


@dataclass(frozen=True)
class FeedbackRecord:
    farmer_hash: str
    parcel_id: str
    timestamp_utc: str
    did_follow: bool
    did_help: bool
    consent_granted: bool
    leaf_photo_sha256: Optional[str] = None
    linked_exposure_cpsi: Optional[float] = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def anonymize_farmer_id(phone_or_id: str, salt: str = "agrisense-dpdp-2023") -> str:
    """One-way SHA-256 pseudonymization so raw phone numbers never sit in analytics logs."""
    return hashlib.sha256(f"{salt}:{phone_or_id.strip()}".encode("utf-8")).hexdigest()[:20]


def record_farmer_feedback(
    farmer_id: str,
    parcel_id: str,
    did_follow: bool,
    did_help: bool,
    consent_granted: bool,
    leaf_photo_bytes: Optional[bytes] = None,
    linked_exposure_cpsi: Optional[float] = None,
    feedback_path: Optional[Path] = None,
) -> Optional[FeedbackRecord]:
    """Store de-identified feedback (and optional leaf-photo hash) only when explicit consent is granted."""
    if not consent_granted:
        return None
    f_path = feedback_path or (get_settings().data_dir / "farmer_feedback.jsonl")
    f_path.parent.mkdir(parents=True, exist_ok=True)
    photo_hash = hashlib.sha256(leaf_photo_bytes).hexdigest() if leaf_photo_bytes else None

    rec = FeedbackRecord(
        farmer_hash=anonymize_farmer_id(farmer_id),
        parcel_id=parcel_id,
        timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        did_follow=did_follow,
        did_help=did_help,
        consent_granted=True,
        leaf_photo_sha256=photo_hash,
        linked_exposure_cpsi=linked_exposure_cpsi,
    )
    with f_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec.to_dict()) + "\n")
    return rec


def delete_farmer_feedback(farmer_id: str, feedback_path: Optional[Path] = None) -> int:
    """DPDP Act 2023 right-to-erasure helper removing all records for farmer_id."""
    f_path = feedback_path or (get_settings().data_dir / "farmer_feedback.jsonl")
    if not f_path.exists():
        return 0
    target_hash = anonymize_farmer_id(farmer_id)
    kept: List[str] = []
    removed = 0
    for line in f_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get("farmer_hash") == target_hash:
            removed += 1
        else:
            kept.append(line)
    f_path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    return removed


def allow_alert_under_budget(
    severity: str,
    recent_alert_timestamps_utc: List[str],
    weekly_non_emergency_budget: int = 3,
    helpfulness_rate: float = 0.7,
    now_utc: Optional[datetime] = None,
) -> tuple[bool, str]:
    """Adaptive alert-budget controller preventing alert fatigue while preserving EMERGENCY recall."""
    sev = severity.strip().upper()
    if sev == "EMERGENCY":
        return True, "EMERGENCY alerts always bypass weekly alert budget."

    now = now_utc or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=7)
    recent_count = 0
    for ts in recent_alert_timestamps_utc:
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            if dt >= cutoff:
                recent_count += 1
        except ValueError:
            continue

    # Adaptive budget: tighten by 1 if farmer feedback helpfulness is low
    effective_budget = max(1, weekly_non_emergency_budget - (1 if helpfulness_rate < 0.4 else 0))
    if recent_count >= effective_budget:
        return False, f"Suppressed {sev} alert: weekly budget ({recent_count}/{effective_budget}) exhausted."
    return True, f"Allowed {sev} alert ({recent_count + 1}/{effective_budget} weekly budget)."
