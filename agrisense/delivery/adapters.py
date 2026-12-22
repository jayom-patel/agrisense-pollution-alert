"""F6: Pluggable delivery adapters (WhatsApp Voice, IVR, SMS, Dry-Run)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Protocol

from src.advisory.whatsapp_sender import send_whatsapp_message
from src.config import get_settings


@dataclass(frozen=True)
class DeliveryReceipt:
    channel: str
    recipient: str
    language: str
    delivered: bool
    provider_id: str
    timestamp_utc: str
    note: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class DeliveryAdapter(Protocol):
    def send(self, recipient: str, text: str, lang: str = "mr") -> DeliveryReceipt: ...


class DryRunAdapter:
    """Offline-safe adapter logging messages to data/delivery_log.jsonl."""

    def __init__(self, log_path: Path | None = None, channel: str = "dry_run") -> None:
        self.log_path = log_path or (get_settings().data_dir / "delivery_log.jsonl")
        self.channel = channel

    def send(self, recipient: str, text: str, lang: str = "mr") -> DeliveryReceipt:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        receipt = DeliveryReceipt(
            channel=self.channel,
            recipient=recipient,
            language=lang,
            delivered=True,
            provider_id=f"DRY-{self.channel.upper()}-{ts}",
            timestamp_utc=ts,
            note="Recorded in local dry-run log.",
        )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**receipt.to_dict(), "text": text}, ensure_ascii=False) + "\n")
        return receipt


class SMSAdapter(DryRunAdapter):
    """Twilio SMS adapter with automatic dry-run fallback when unconfigured."""

    def __init__(self, log_path: Path | None = None) -> None:
        super().__init__(log_path=log_path, channel="sms")

    def send(self, recipient: str, text: str, lang: str = "mr") -> DeliveryReceipt:
        settings = get_settings()
        if settings.alert_mode == "twilio" and settings.twilio_account_sid and settings.twilio_auth_token and settings.twilio_from_number:
            try:
                from twilio.rest import Client  # type: ignore

                client = Client(settings.twilio_account_sid, settings.twilio_auth_token)
                msg = client.messages.create(body=text, from_=settings.twilio_from_number, to=recipient)
                return DeliveryReceipt(
                    channel="sms",
                    recipient=recipient,
                    language=lang,
                    delivered=True,
                    provider_id=str(msg.sid),
                    timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    note="Sent via Twilio SMS.",
                )
            except Exception as exc:
                receipt = super().send(recipient, text, lang)
                return DeliveryReceipt(**{**receipt.to_dict(), "note": f"Twilio SMS fallback ({type(exc).__name__})."})
        return super().send(recipient, text, lang)


class WhatsAppVoiceAdapter(DryRunAdapter):
    """Live WhatsApp text/voice-note adapter via Twilio, Meta Cloud API, or dry-run wa.me fallback."""

    def __init__(self, log_path: Path | None = None) -> None:
        super().__init__(log_path=log_path, channel="whatsapp_voice")

    def send(self, recipient: str, text: str, lang: str = "mr") -> DeliveryReceipt:
        res = send_whatsapp_message(recipient=recipient, message=text, provider="auto")
        if res.provider in {"twilio", "whatsapp_cloud"} and res.success:
            return DeliveryReceipt(
                channel=self.channel,
                recipient=res.recipient_e164,
                language=lang,
                delivered=True,
                provider_id=res.message_id,
                timestamp_utc=res.timestamp_utc,
                note=res.detail,
            )
        receipt = super().send(res.recipient_e164, text, lang)
        return DeliveryReceipt(**{**receipt.to_dict(), "note": f"{res.detail} | Link: {res.wa_me_url}"})


class IVRAdapter(DryRunAdapter):
    """Feature-phone IVR voice call stub (TwiML / Exotel pluggable interface)."""

    def __init__(self, log_path: Path | None = None) -> None:
        super().__init__(log_path=log_path, channel="ivr")


def get_delivery_adapter(channel: str = "dry_run") -> DeliveryAdapter:
    ch = channel.strip().lower()
    if ch == "sms":
        return SMSAdapter()
    if ch in {"whatsapp", "whatsapp_voice"}:
        return WhatsAppVoiceAdapter()
    if ch == "ivr":
        return IVRAdapter()
    return DryRunAdapter()
