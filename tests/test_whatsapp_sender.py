"""Unit tests for WhatsApp messaging (Twilio WhatsApp, Meta Cloud API, E.164 normalization, wa.me)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agrisense.delivery.adapters import WhatsAppVoiceAdapter
from src.advisory.whatsapp_sender import (
    build_whatsapp_web_link,
    format_twilio_whatsapp_address,
    normalize_phone_e164,
    send_via_twilio_whatsapp,
    send_via_whatsapp_cloud_api,
    send_whatsapp_message,
)


def test_phone_normalization_and_wa_me_link():
    assert normalize_phone_e164("9876543210") == "+919876543210"
    assert normalize_phone_e164("09876543210") == "+919876543210"
    assert normalize_phone_e164("whatsapp:+91 98765 43210") == "+919876543210"
    assert format_twilio_whatsapp_address("9876543210") == "whatsapp:+919876543210"

    with pytest.raises(ValueError):
        normalize_phone_e164("   ")

    link = build_whatsapp_web_link("9876543210", "AgriGuard Alert: फवारणी थांबवा")
    assert link.startswith("https://wa.me/919876543210?text=")
    assert "AgriGuard" in link


def test_send_via_whatsapp_cloud_api_mocked(monkeypatch):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"messages": [{"id": "wamid.HBgMOTE5ODc2NTQzMjEw"}]}
    monkeypatch.setattr("src.advisory.whatsapp_sender.requests.post", lambda *a, **kw: mock_resp)

    res = send_via_whatsapp_cloud_api(
        recipient="9876543210",
        message="Test WhatsApp Cloud Alert",
        access_token="test-token",
        phone_number_id="1234567890",
    )
    assert res.success is True
    assert res.provider == "whatsapp_cloud"
    assert res.message_id == "wamid.HBgMOTE5ODc2NTQzMjEw"
    assert res.recipient_e164 == "+919876543210"


def test_send_via_twilio_whatsapp_mocked(monkeypatch):
    captured = {}

    class FakeMessages:
        def create(self, body, from_, to):
            captured["body"] = body
            captured["from_"] = from_
            captured["to"] = to
            return SimpleNamespace(sid="SM1234567890")

    class FakeClient:
        def __init__(self, sid, token):
            captured["sid"] = sid
            captured["token"] = token
            self.messages = FakeMessages()

    monkeypatch.setitem(__import__("sys").modules, "twilio.rest", SimpleNamespace(Client=FakeClient))
    res = send_via_twilio_whatsapp(
        recipient="9876543210",
        message="Twilio Alert",
        account_sid="ACtest",
        auth_token="toktest",
        from_whatsapp="+14155238886",
    )
    assert res.success is True
    assert res.provider == "twilio"
    assert res.message_id == "SM1234567890"
    assert captured["from_"] == "whatsapp:+14155238886"
    assert captured["to"] == "whatsapp:+919876543210"


def test_dry_run_whatsapp_and_adapter(tmp_path, monkeypatch):
    monkeypatch.delenv("TWILIO_ACCOUNT_SID", raising=False)
    monkeypatch.delenv("WHATSAPP_CLOUD_ACCESS_TOKEN", raising=False)

    res = send_whatsapp_message("9876543210", "Offline preview", provider="auto")
    assert res.success is True
    assert res.provider == "dry_run"
    assert res.wa_me_url.startswith("https://wa.me/919876543210?text=")

    adapter = WhatsAppVoiceAdapter(log_path=tmp_path / "wa.jsonl")
    receipt = adapter.send("9876543210", "Marathi message", lang="mr")
    assert receipt.delivered is True
    assert "https://wa.me/919876543210" in receipt.note
