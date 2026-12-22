"""Dedicated WhatsApp Messaging Client (Twilio WhatsApp, Meta WhatsApp Cloud API, and wa.me Link)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Dict, Optional
from urllib.parse import quote

import requests

from src.config import get_settings


@dataclass(frozen=True)
class WhatsAppSendResult:
    success: bool
    provider: str  # "twilio" | "whatsapp_cloud" | "dry_run" | "error"
    recipient_e164: str
    message_id: str
    wa_me_url: str
    timestamp_utc: str
    detail: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def normalize_phone_e164(phone: str, default_country_code: str = "+91") -> str:
    """Normalize local/formatted phone numbers into E.164 format (defaults to India +91 for 10-digit numbers)."""
    cleaned = phone.strip()
    if cleaned.lower().startswith("whatsapp:"):
        cleaned = cleaned[9:].strip()
    digits = re.sub(r"\D", "", cleaned)
    if not digits:
        raise ValueError("Recipient phone number cannot be empty.")
    if cleaned.startswith("+"):
        return f"+{digits}"
    if len(digits) == 10:
        cc = default_country_code if default_country_code.startswith("+") else f"+{default_country_code}"
        return f"{cc}{digits}"
    if digits.startswith("0") and len(digits) == 11:
        cc = default_country_code if default_country_code.startswith("+") else f"+{default_country_code}"
        return f"{cc}{digits[1:]}"
    return f"+{digits}"


def format_twilio_whatsapp_address(phone: str) -> str:
    """Ensure address has the exact 'whatsapp:+...' prefix required by Twilio WhatsApp."""
    e164 = normalize_phone_e164(phone)
    return f"whatsapp:{e164}"


def build_whatsapp_web_link(recipient: str, message: str) -> str:
    """Generate a 1-click https://wa.me/... URL pre-filled with the farmer's WhatsApp message."""
    e164 = normalize_phone_e164(recipient)
    digits_only = e164.lstrip("+")
    return f"https://wa.me/{digits_only}?text={quote(message, safe='')}"


def send_via_twilio_whatsapp(
    recipient: str,
    message: str,
    account_sid: Optional[str] = None,
    auth_token: Optional[str] = None,
    from_whatsapp: Optional[str] = None,
) -> WhatsAppSendResult:
    """Send a live WhatsApp message using Twilio's Programmable Messaging API."""
    settings = get_settings()
    sid = (account_sid or settings.twilio_account_sid).strip()
    token = (auth_token or settings.twilio_auth_token).strip()
    sender = (from_whatsapp or settings.twilio_whatsapp_from).strip()
    e164 = normalize_phone_e164(recipient)
    wa_link = build_whatsapp_web_link(e164, message)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if not sid or not token or not sender:
        return WhatsAppSendResult(
            success=False,
            provider="error",
            recipient_e164=e164,
            message_id="",
            wa_me_url=wa_link,
            timestamp_utc=now_iso,
            detail="Missing TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, or TWILIO_WHATSAPP_FROM in .env.",
        )

    try:
        from twilio.rest import Client  # type: ignore

        client = Client(sid, token)
        from_addr = format_twilio_whatsapp_address(sender)
        to_addr = format_twilio_whatsapp_address(e164)
        tw_msg = client.messages.create(body=message, from_=from_addr, to=to_addr)
        return WhatsAppSendResult(
            success=True,
            provider="twilio",
            recipient_e164=e164,
            message_id=str(tw_msg.sid),
            wa_me_url=wa_link,
            timestamp_utc=now_iso,
            detail=f"Sent via Twilio WhatsApp to {to_addr} (SID: {tw_msg.sid}).",
        )
    except Exception as exc:  # noqa: BLE001
        return WhatsAppSendResult(
            success=False,
            provider="error",
            recipient_e164=e164,
            message_id="",
            wa_me_url=wa_link,
            timestamp_utc=now_iso,
            detail=f"Twilio WhatsApp delivery failed: {exc}",
        )


def send_via_whatsapp_cloud_api(
    recipient: str,
    message: str,
    access_token: Optional[str] = None,
    phone_number_id: Optional[str] = None,
    api_version: str = "v21.0",
) -> WhatsAppSendResult:
    """Send a live WhatsApp text message via Meta WhatsApp Cloud API (graph.facebook.com)."""
    settings = get_settings()
    token = (access_token or settings.whatsapp_cloud_access_token).strip()
    phone_id = (phone_number_id or settings.whatsapp_phone_number_id).strip()
    e164 = normalize_phone_e164(recipient)
    wa_link = build_whatsapp_web_link(e164, message)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if not token or not phone_id:
        return WhatsAppSendResult(
            success=False,
            provider="error",
            recipient_e164=e164,
            message_id="",
            wa_me_url=wa_link,
            timestamp_utc=now_iso,
            detail="Missing WHATSAPP_CLOUD_ACCESS_TOKEN or WHATSAPP_PHONE_NUMBER_ID in .env.",
        )

    url = f"https://graph.facebook.com/{api_version}/{phone_id}/messages"
    payload = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": e164.lstrip("+"),
        "type": "text",
        "text": {"preview_url": False, "body": message},
    }
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=12)
        if resp.status_code in {200, 201}:
            data = resp.json()
            msgs = data.get("messages") or [{}]
            msg_id = str(msgs[0].get("id", ""))
            return WhatsAppSendResult(
                success=True,
                provider="whatsapp_cloud",
                recipient_e164=e164,
                message_id=msg_id,
                wa_me_url=wa_link,
                timestamp_utc=now_iso,
                detail=f"Sent via Meta WhatsApp Cloud API to {e164} (ID: {msg_id}).",
            )
        return WhatsAppSendResult(
            success=False,
            provider="error",
            recipient_e164=e164,
            message_id="",
            wa_me_url=wa_link,
            timestamp_utc=now_iso,
            detail=f"Meta WhatsApp Cloud API HTTP {resp.status_code}: {resp.text[:250]}",
        )
    except Exception as exc:  # noqa: BLE001
        return WhatsAppSendResult(
            success=False,
            provider="error",
            recipient_e164=e164,
            message_id="",
            wa_me_url=wa_link,
            timestamp_utc=now_iso,
            detail=f"Meta WhatsApp Cloud API request failed: {exc}",
        )


def send_whatsapp_message(
    recipient: str,
    message: str,
    provider: str = "auto",
    twilio_sid: Optional[str] = None,
    twilio_token: Optional[str] = None,
    twilio_whatsapp_from: Optional[str] = None,
    cloud_access_token: Optional[str] = None,
    cloud_phone_number_id: Optional[str] = None,
) -> WhatsAppSendResult:
    """Send a WhatsApp message using Twilio, Meta Cloud API, or dry-run with wa.me link."""
    settings = get_settings()
    e164 = normalize_phone_e164(recipient)
    wa_link = build_whatsapp_web_link(e164, message)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    has_twilio = bool((twilio_sid or settings.twilio_account_sid) and (twilio_token or settings.twilio_auth_token) and (twilio_whatsapp_from or settings.twilio_whatsapp_from))
    has_cloud = bool((cloud_access_token or settings.whatsapp_cloud_access_token) and (cloud_phone_number_id or settings.whatsapp_phone_number_id))

    chosen = provider.strip().lower()
    if chosen == "auto":
        if settings.alert_mode == "whatsapp_cloud" or (has_cloud and not has_twilio):
            chosen = "whatsapp_cloud"
        elif settings.alert_mode == "twilio" or has_twilio:
            chosen = "twilio"
        else:
            chosen = "dry_run"

    if chosen == "twilio":
        return send_via_twilio_whatsapp(
            recipient=e164,
            message=message,
            account_sid=twilio_sid,
            auth_token=twilio_token,
            from_whatsapp=twilio_whatsapp_from,
        )
    if chosen == "whatsapp_cloud":
        return send_via_whatsapp_cloud_api(
            recipient=e164,
            message=message,
            access_token=cloud_access_token,
            phone_number_id=cloud_phone_number_id,
        )

    return WhatsAppSendResult(
        success=True,
        provider="dry_run",
        recipient_e164=e164,
        message_id=f"DRYRUN-WA-{datetime.now(timezone.utc).strftime('%H%M%S')}",
        wa_me_url=wa_link,
        timestamp_utc=now_iso,
        detail="Simulated locally (no live WhatsApp API keys set). Use the wa.me link to send directly via WhatsApp.",
    )
