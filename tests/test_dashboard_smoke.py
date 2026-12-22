"""Headless Streamlit AppTest smoke test for app/Dashboard.py."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

from src.config import ROOT_DIR


def test_dashboard_renders_without_exception():
    at = AppTest.from_file(str(ROOT_DIR / "app" / "Dashboard.py"), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 4
