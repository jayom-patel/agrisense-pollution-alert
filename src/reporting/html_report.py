"""Self-contained HTML report & voice-enabled Action Plan generator (haveli_pollution_report.html)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from jinja2 import Template

from agrisense.dss.paow import PAOWPlanResult
from agrisense.fusion.pw_cpsi import PWCPSIResult
from agrisense.i18n.loader import load_locale
from agrisense.i18n.verifier import build_browser_tts_button_html
from agrisense.ingest.landcover_gate import LandCoverGateResult
from agrisense.ingest.plot_zones import PlotZoningResult
from src.advisory.action_advisor import AdvisoryPlan
from src.models.calibration import CalibrationResult
from src.models.plume_forecaster import PlumeForecastResult
from src.models.stomatal_risk_engine import VSURSResult
from src.models.stress_disentangler import StressAttributionResult


HTML_TEMPLATE = Template(
    """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>AgriSense / AgriGuard-VS — Haveli Action Plan & Exposure Report</title>
  <style>
    body { font-family: "Segoe UI", Arial, sans-serif; margin: 28px; color: #14261c; background: #f7faf7; }
    .header { background: #1b7a43; color: #fff; padding: 18px 22px; border-radius: 10px; }
    .disclaimer { background: #fff4e5; border-left: 6px solid #d95f02; padding: 12px 16px; border-radius: 6px; margin: 14px 0; font-weight: 600; }
    .limits { background: #eef4ef; border-left: 6px solid #2980b9; padding: 12px 16px; border-radius: 6px; margin: 14px 0; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin: 18px 0; }
    .card { background: #fff; border: 1px solid #d5e3d8; border-radius: 8px; padding: 14px; }
    .metric { font-size: 1.45rem; font-weight: 700; color: #1b7a43; }
    .label { font-size: 0.82rem; color: #4d6255; text-transform: uppercase; }
    .prov { font-size: 0.75rem; color: #546e7a; margin-top: 4px; }
    .hash { font-family: Consolas, monospace; font-size: 0.82rem; word-break: break-all; background: #eef4ef; padding: 10px; border-radius: 6px; }
    .zone-grid { display: grid; grid-template-columns: repeat(3, minmax(90px, 1fr)); gap: 8px; max-width: 420px; }
    .zone-cell { padding: 10px; border-radius: 6px; border: 1px solid #cfd8dc; text-align: center; background: #fff; font-size: 0.85rem; }
    .zone-weak { background: #fdecea; border-color: #e57373; }
    h2 { color: #144d2b; border-bottom: 1px solid #d5e3d8; padding-bottom: 4px; margin-top: 24px; }
    ul { line-height: 1.55; }
  </style>
</head>
<body>
  <div class="header">
    <h1 style="margin:0;">AgriSense / AgriGuard-VS — Haveli Action Plan &amp; Report</h1>
    <p style="margin:6px 0 0 0;">Parcel: {{ parcel_name }} | Crop: {{ crop }} ({{ growth_stage }}) | Issued (IST): {{ cert.issued_at_ist }}</p>
  </div>

  <div class="disclaimer">{{ loc.mandatory_disclaimer }}</div>

  {% if tts_html %}
  <div style="margin:12px 0;">{{ tts_html | safe }}</div>
  {% endif %}

  <div class="grid">
    <div class="card">
      <div class="label">VSURS Phytotoxicity</div>
      <div class="metric">{{ "%.1f"|format(vsurs.vsurs_score) }} / 100</div>
      <div>Tier: {{ vsurs.risk_tier }} (g_s={{ "%.2f"|format(vsurs.stomatal_conductance_gs) }}, VPD={{ "%.2f"|format(vsurs.vpd_kpa) }} kPa)</div>
      <div class="prov">Provenance: inferred / satellite-modelled</div>
    </div>
    {% if cpsi %}
    <div class="card">
      <div class="label">PW-CPSI ({{ cpsi.window_days }}d, Indicative)</div>
      <div class="metric">{{ "%.1f"|format(cpsi.cpsi_score) }} / 100</div>
      <div>Band: {{ cpsi.stress_band }} | Yield risk: {{ cpsi.indicative_yield_at_risk_pct[0] }}–{{ cpsi.indicative_yield_at_risk_pct[1] }}% (indicative)</div>
      <div class="prov">{{ cpsi.provenance.badge_text() }}</div>
    </div>
    {% endif %}
    <div class="card">
      <div class="label">Upwind Plume ETA</div>
      <div class="metric">{{ "%.0f"|format(plume.intersection_probability * 100) }}%</div>
      <div>{{ plume.source_attribution_tag }}</div>
      <div class="prov">Provenance: inferred (wind + priors)</div>
    </div>
    <div class="card">
      <div class="label">OpenAQ Ground Calibration</div>
      <div class="metric">r = {{ "%.3f"|format(calibration.pearson_r) }}</div>
      <div>{{ calibration.station_name }} (~{{ calibration.proxy_distance_km }} km)</div>
      <div class="prov">Provenance: measured / proxy</div>
    </div>
  </div>

  {% if gate %}
  <h2>Farmland &amp; Data Availability Gate (ESA WorldCover)</h2>
  <p><strong>{{ gate.gate_status }}:</strong> {{ gate.message }} (Cropland: {{ gate.cropland_pct }}% | Built-up: {{ gate.built_up_pct }}% | {{ gate.provenance.badge_text() }})</p>
  {% endif %}

  <h2>Prescriptive Agronomic Actions ({{ advisory.alert_severity }})</h2>
  <ul>
    {% for item in advisory.action_checklist %}
    <li>{{ item }}</li>
    {% endfor %}
  </ul>

  {% if paow %}
  <h2>Pollution-Aware Operation Windows (PAOW)</h2>
  <p>{{ paow.assumptions_note }} Estimated avoidable waste: <strong>INR {{ "%.0f"|format(paow.avoided_input_waste_inr_per_ha) }}/ha</strong>, <strong>{{ "%.0f"|format(paow.avoided_water_waste_l_per_ha) }} L/ha water</strong>.</p>
  {% endif %}

  {% if zones %}
  <h2>3×3 Sentinel-2 NDVI Plot Zoning</h2>
  <div class="zone-grid">
    {% for cell in zones.cells %}
    <div class="zone-cell {% if cell.status == 'weak' %}zone-weak{% endif %}">
      <strong>{{ cell.edge_label }}</strong><br/>
      NDVI: {{ cell.ndvi_median if cell.ndvi_median is not none else "unknown" }}<br/>
      <em>{{ cell.status }}</em>
    </div>
    {% endfor %}
  </div>
  {% endif %}

  <h2>Disentangled Stress Diagnostics (NDRE vs NDMI)</h2>
  <p>{{ stress.explanation }}</p>

  <div class="limits">
    <strong>{{ loc.limitations_title }}:</strong> {{ loc.limitations_body }}<br/><br/>
    <strong>OpenAQ Proxy &amp; Unit Transparency:</strong> {{ calibration.unit_disclaimer }}
  </div>

  <h2>Tamper-Evident SHA-256 Certificate Hash</h2>
  <div class="hash">Certificate ID: {{ cert.certificate_id }}<br/>SHA-256: {{ cert.verification.payload_sha256 }}</div>
</body>
</html>
"""
)


def write_haveli_html_report(
    output_path: Path | str,
    parcel_name: str,
    vsurs: VSURSResult,
    plume: PlumeForecastResult,
    stress: StressAttributionResult,
    calibration: CalibrationResult,
    advisory: AdvisoryPlan,
    certificate: Dict[str, Any],
    cpsi: Optional[PWCPSIResult] = None,
    paow: Optional[PAOWPlanResult] = None,
    gate: Optional[LandCoverGateResult] = None,
    zones: Optional[PlotZoningResult] = None,
    tts_speech_text: Optional[str] = None,
    lang: str = "en",
) -> Path:
    """Render and write self-contained haveli_pollution_report.html."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    loc = load_locale(lang)
    tts_html = build_browser_tts_button_html(tts_speech_text, lang=lang) if tts_speech_text else ""

    html = HTML_TEMPLATE.render(
        parcel_name=parcel_name,
        crop=vsurs.crop,
        growth_stage=vsurs.growth_stage,
        vsurs=vsurs,
        plume=plume,
        stress=stress,
        calibration=calibration,
        advisory=advisory,
        cert=certificate,
        cpsi=cpsi,
        paow=paow,
        gate=gate,
        zones=zones,
        loc=loc,
        tts_html=tts_html,
    )
    out.write_text(html, encoding="utf-8")
    return out
