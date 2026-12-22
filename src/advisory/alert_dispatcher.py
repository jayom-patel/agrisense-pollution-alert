"""Twilio SMS/WhatsApp & Dry-Run Alert Dispatcher with Hysteresis/Cooldown State Machine."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

from src.advisory.whatsapp_sender import build_whatsapp_web_link, send_whatsapp_message
from src.config import get_settings


STATE_ORDER = {"NORMAL": 0, "WATCH": 1, "CRITICAL": 2}


@dataclass(frozen=True)
class DispatchDecision:
    parcel_id: str
    previous_state: str
    new_state: str
    should_send: bool
    reason: str
    mode: str
    channel: str
    delivered: bool
    provider_sid: str
    timestamp_utc: str
    message_preview: str
    wa_me_url: str = ""

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _compute_hysteresis_state(
    previous_state: str,
    vsurs_score: float,
    plume_probability: float,
) -> str:
    """Compute next alert state with separate escalation/de-escalation thresholds."""
    prev = previous_state if previous_state in STATE_ORDER else "NORMAL"

    if prev == "NORMAL":
        if vsurs_score >= 70.0 or (plume_probability >= 0.72 and vsurs_score >= 52.0):
            return "CRITICAL"
        if vsurs_score >= 45.0 or plume_probability >= 0.45:
            return "WATCH"
        return "NORMAL"

    if prev == "WATCH":
        if vsurs_score >= 70.0 or (plume_probability >= 0.72 and vsurs_score >= 52.0):
            return "CRITICAL"
        if vsurs_score < 32.0 and plume_probability < 0.30:
            return "NORMAL"
        return "WATCH"

    # prev == "CRITICAL"
    if vsurs_score < 32.0 and plume_probability < 0.30:
        return "NORMAL"
    if vsurs_score < 58.0 and plume_probability < 0.60:
        return "WATCH"
    return "CRITICAL"


def _load_state_store(path: Path) -> Dict[str, Dict[str, object]]:
    if path.exists() and path.stat().st_size > 0:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_state_store(path: Path, state: Dict[str, Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def evaluate_and_dispatch_alert(
    parcel_id: str,
    vsurs_score: float,
    plume_probability: float,
    message: str,
    recipient: str = "+910000000000",
    channel: str = "whatsapp",
    cooldown_hours: float = 6.0,
    now_utc: Optional[datetime] = None,
    state_file: Optional[Path] = None,
    log_file: Optional[Path] = None,
    force_dry_run: bool = False,
) -> DispatchDecision:
    """Evaluate hysteresis/cooldown rules and send via Twilio or dry-run simulator."""
    settings = get_settings()
    data_dir = settings.data_dir
    s_path = state_file or (data_dir / "alert_state.json")
    l_path = log_file or (data_dir / "alert_log.jsonl")
    now = now_utc or datetime.now(timezone.utc)
    now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")

    store = _load_state_store(s_path)
    prev_entry = store.get(parcel_id, {})
    prev_state = str(prev_entry.get("state", "NORMAL"))
    last_sent_raw = prev_entry.get("last_alert_utc")

    new_state = _compute_hysteresis_state(prev_state, vsurs_score, plume_probability)
    hours_since_last = float("inf")
    if isinstance(last_sent_raw, str) and last_sent_raw:
        try:
            last_dt = datetime.fromisoformat(last_sent_raw.replace("Z", "+00:00"))
            hours_since_last = (now - last_dt).total_seconds() / 3600.0
        except Exception:
            hours_since_last = float("inf")

    # Alert fatigue guard: send only on upward transitions, de-escalation to NORMAL after prior alert,
    # or sustained CRITICAL beyond cooldown_hours.
    should_send = False
    reason = "Suppressed: no state transition."
    if STATE_ORDER[new_state] > STATE_ORDER[prev_state]:
        should_send = True
        reason = f"Escalation transition {prev_state} -> {new_state}."
    elif prev_state != "NORMAL" and new_state == "NORMAL":
        should_send = True
        reason = f"All-clear de-escalation {prev_state} -> NORMAL."
    elif new_state == "CRITICAL" and hours_since_last >= cooldown_hours:
        should_send = True
        reason = f"Sustained CRITICAL alert past {cooldown_hours:.1f}h cooldown."
    elif new_state == prev_state and new_state != "NORMAL":
        reason = f"Suppressed duplicate alert in {new_state} state (cooldown {cooldown_hours:.1f}h)."

    mode = "dry_run" if force_dry_run else settings.alert_mode
    delivered = False
    provider_sid = "none"
    wa_url = build_whatsapp_web_link(recipient, message) if channel == "whatsapp" else ""

    if should_send:
        if channel == "whatsapp" and mode in {"twilio", "whatsapp_cloud"}:
            wa_res = send_whatsapp_message(recipient=recipient, message=message, provider=mode)
            if wa_res.success:
                mode = wa_res.provider
                provider_sid = wa_res.message_id
                delivered = True
            else:
                mode = "dry_run_fallback"
                provider_sid = f"SIM-WA-ERR:{wa_res.detail[:60]}"
                delivered = False
        elif mode == "twilio" and settings.twilio_account_sid and settings.twilio_auth_token:
            try:
                from twilio.rest import Client  # type: ignore

                client = Client(settings.twilio_account_sid, settings.twilio_auth_token)
                from_num = settings.twilio_from_number
                if from_num:
                    tw_msg = client.messages.create(body=message, from_=from_num, to=recipient)
                    provider_sid = str(tw_msg.sid)
                    delivered = True
                else:
                    mode = "dry_run_fallback"
                    provider_sid = "SIM-MISSING-FROM-NUMBER"
                    delivered = True
            except Exception as exc:
                mode = "dry_run_fallback"
                provider_sid = f"SIM-TWILIO-ERR:{type(exc).__name__}"
                delivered = True
        else:
            provider_sid = f"DRYRUN-{parcel_id[:12]}-{now.strftime('%H%M%S')}"
            delivered = True

        l_path.parent.mkdir(parents=True, exist_ok=True)
        log_record = {
            "timestamp_utc": now_iso,
            "parcel_id": parcel_id,
            "previous_state": prev_state,
            "new_state": new_state,
            "channel": channel,
            "mode": mode,
            "provider_sid": provider_sid,
            "message": message,
        }
        with l_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(log_record, ensure_ascii=False) + "\n")

    store[parcel_id] = {
        "state": new_state,
        "last_alert_utc": now_iso if should_send else last_sent_raw,
        "last_checked_utc": now_iso,
        "last_vsurs": round(vsurs_score, 2),
    }
    _save_state_store(s_path, store)

    return DispatchDecision(
        parcel_id=parcel_id,
        previous_state=prev_state,
        new_state=new_state,
        should_send=should_send,
        reason=reason,
        mode=mode,
        channel=channel,
        delivered=delivered,
        provider_sid=provider_sid,
        timestamp_utc=now_iso,
        message_preview=message,
        wa_me_url=wa_url,
    )
