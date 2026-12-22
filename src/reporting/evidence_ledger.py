"""Module E: Tamper-Evident Geo-Stamped Farm Pollution Exposure Certificate (PDF & JSON + SHA-256)."""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import pandas as pd
from fpdf import FPDF
from fpdf.enums import XPos, YPos

from src.config import bbox_to_geojson_polygon
from src.models.calibration import CalibrationResult
from src.models.plume_forecaster import PlumeForecastResult
from src.models.stomatal_risk_engine import VSURSResult
from src.models.stress_disentangler import StressAttributionResult


HASHED_SECTIONS = (
    "certificate_id",
    "issued_at_utc",
    "issued_at_ist",
    "system_version",
    "parcel",
    "exposure_summary",
    "openaq_calibration",
    "upwind_source_attribution",
    "satellite_exposure_timeline",
)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def compute_certificate_hash(certificate: Dict[str, Any]) -> str:
    """Compute deterministic SHA-256 digest over all evidentiary sections of the certificate."""
    payload = {key: certificate.get(key) for key in HASHED_SECTIONS}
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def verify_exposure_certificate(cert_or_path: Union[Dict[str, Any], Path, str]) -> Tuple[bool, str]:
    """Verify the SHA-256 signature of a JSON exposure certificate."""
    if isinstance(cert_or_path, (Path, str)):
        cert = json.loads(Path(cert_or_path).read_text(encoding="utf-8"))
    else:
        cert = cert_or_path

    verification = cert.get("verification") or {}
    expected = str(verification.get("payload_sha256", ""))
    if not expected:
        return False, "Missing verification.payload_sha256 field."

    actual = compute_certificate_hash(cert)
    if hmac.compare_digest(expected, actual):
        return True, f"Verified intact (SHA-256: {actual[:16]}...)."
    return False, f"Tamper detected! Expected {expected[:16]}..., computed {actual[:16]}...."


def _pdf_safe(text: object) -> str:
    """Convert Unicode symbols cleanly for core PDF Helvetica Latin-1 font."""
    s = str(text)
    replacements = {
        "µ": "u",
        "²": "^2",
        "³": "^3",
        "—": "-",
        "–": "-",
        "’": "'",
        "“": '"',
        "”": '"',
        "≥": ">=",
        "≤": "<=",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    return s.encode("latin-1", errors="replace").decode("latin-1")


def build_exposure_certificate_payload(
    parcel_name: str,
    village: str,
    bbox: Tuple[float, float, float, float],
    area_ha: float,
    crop: str,
    growth_stage: str,
    s5p_df: pd.DataFrame,
    s2_df: pd.DataFrame,
    vsurs_series_df: pd.DataFrame,
    latest_vsurs: VSURSResult,
    calibration: CalibrationResult,
    plume: PlumeForecastResult,
    stress: StressAttributionResult,
    issued_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Build canonical, SHA-256-sealed Farm Pollution Exposure Certificate dictionary."""
    ts_utc = (issued_utc or datetime.now(timezone.utc)).replace(microsecond=0)
    ts_ist = ts_utc + timedelta(hours=5, minutes=30)
    cert_id = f"AGVS-CERT-{ts_utc.strftime('%Y%m%d-%H%M%S')}"

    # Merge timeline cleanly
    timeline_df = s5p_df.copy()
    if not s2_df.empty:
        s2_cols = [c for c in ("date", "ndvi", "ndre", "ndmi") if c in s2_df.columns]
        timeline_df = pd.merge(timeline_df, s2_df[s2_cols], on="date", how="left")
    if not vsurs_series_df.empty and "vsurs_score" in vsurs_series_df.columns:
        timeline_df = pd.merge(
            timeline_df,
            vsurs_series_df[["date", "vsurs_score"]],
            on="date",
            how="left",
        )
    timeline_df = timeline_df.sort_values("date").tail(30).reset_index(drop=True)

    timeline_records = []
    for _, row in timeline_df.iterrows():
        timeline_records.append(
            {
                "date": str(row.get("date", "")),
                "no2_mol_m2": round(float(row.get("no2_mol_m2", 0.0) or 0.0), 8),
                "so2_mol_m2": round(float(row.get("so2_mol_m2", 0.0) or 0.0), 8),
                "o3_mol_m2": round(float(row.get("o3_mol_m2", 0.0) or 0.0), 6),
                "aer_ai": round(float(row.get("aer_ai", 0.0) or 0.0), 4),
                "ndvi": round(float(row.get("ndvi", 0.0) or 0.0), 4) if pd.notna(row.get("ndvi")) else None,
                "ndre": round(float(row.get("ndre", 0.0) or 0.0), 4) if pd.notna(row.get("ndre")) else None,
                "ndmi": round(float(row.get("ndmi", 0.0) or 0.0), 4) if pd.notna(row.get("ndmi")) else None,
                "vsurs_score": round(float(row.get("vsurs_score", 0.0) or 0.0), 2)
                if pd.notna(row.get("vsurs_score"))
                else None,
            }
        )

    certificate: Dict[str, Any] = {
        "certificate_id": cert_id,
        "issued_at_utc": ts_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "issued_at_ist": ts_ist.strftime("%Y-%m-%dT%H:%M:%S+05:30"),
        "system_version": "AgriGuard-VS 2.0",
        "parcel": {
            "parcel_name": parcel_name,
            "village": village,
            "bbox_minlon_minlat_maxlon_maxlat": [round(float(x), 5) for x in bbox],
            "geojson": bbox_to_geojson_polygon(bbox),
            "area_ha": round(float(area_ha), 2),
            "crop": crop,
            "growth_stage": growth_stage,
        },
        "exposure_summary": {
            "window_days": len(timeline_records),
            "peak_no2_mol_m2": round(float(s5p_df["no2_mol_m2"].max()), 8) if not s5p_df.empty else 0.0,
            "peak_so2_mol_m2": round(float(s5p_df["so2_mol_m2"].max()), 8) if "so2_mol_m2" in s5p_df.columns else 0.0,
            "peak_o3_mol_m2": round(float(s5p_df["o3_mol_m2"].max()), 6) if "o3_mol_m2" in s5p_df.columns else 0.0,
            "peak_aer_ai": round(float(s5p_df["aer_ai"].max()), 4) if "aer_ai" in s5p_df.columns else 0.0,
            "latest_vsurs_score": latest_vsurs.vsurs_score,
            "latest_vsurs_tier": latest_vsurs.risk_tier,
            "peak_vsurs_score": round(float(vsurs_series_df["vsurs_score"].max()), 2)
            if not vsurs_series_df.empty
            else latest_vsurs.vsurs_score,
            "ndre_anomaly_delta": stress.ndre_anomaly_delta,
            "ndmi_anomaly_delta": stress.ndmi_anomaly_delta,
            "ndvi_anomaly_delta": stress.ndvi_anomaly_delta,
            "stress_classification": stress.classification,
            "stress_optimal_lag_days": stress.optimal_lag_days,
            "stress_lag_correlation_r": stress.lag_correlation_r,
            "stress_confidence_pct": stress.confidence_pct,
        },
        "openaq_calibration": calibration.to_dict(),
        "upwind_source_attribution": {
            "source_attribution_tag": plume.source_attribution_tag,
            "dominant_source_name": plume.dominant_source_name,
            "intersection_probability": plume.intersection_probability,
            "confidence_score": plume.confidence_score,
            "arrival_window_hours": list(plume.arrival_window_hours) if plume.arrival_window_hours else None,
            "peak_eta_hours": plume.peak_eta_hours,
        },
        "satellite_exposure_timeline": timeline_records,
    }

    digest = compute_certificate_hash(certificate)
    certificate["verification"] = {
        "algorithm": "SHA-256",
        "canonicalization": "json.dumps(sort_keys=True, separators=(',', ':'))",
        "hashed_sections": list(HASHED_SECTIONS),
        "payload_sha256": digest,
    }
    return certificate


def render_certificate_pdf_bytes(certificate: Dict[str, Any]) -> bytes:
    """Render an audit-ready A4 PDF Exposure Certificate using pure-Python fpdf2."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    # Header Banner
    pdf.set_fill_color(27, 122, 67)
    pdf.rect(0, 0, 210, 28, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 15)
    pdf.set_xy(12, 7)
    pdf.cell(0, 8, _pdf_safe("AgriGuard-VS | Tamper-Evident Farm Pollution Exposure Certificate"))
    pdf.set_font("Helvetica", "", 9)
    pdf.set_xy(12, 16)
    pdf.cell(
        0,
        6,
        _pdf_safe(
            f"Certificate ID: {certificate['certificate_id']}  |  Issued (IST): {certificate['issued_at_ist']}"
        ),
    )

    pdf.set_text_color(20, 38, 28)
    pdf.set_y(34)

    def _section_title(title: str) -> None:
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_fill_color(235, 243, 236)
        pdf.cell(0, 7, _pdf_safe(f"  {title}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True)
        pdf.ln(2)
        pdf.set_font("Helvetica", "", 9.5)

    # 1. Parcel & Crop Profile
    p = certificate["parcel"]
    _section_title("1. Farmer Parcel Profile & Geofence")
    pdf.multi_cell(
        0,
        5.5,
        _pdf_safe(
            f"Parcel: {p['parcel_name']} ({p['village']})\n"
            f"Crop & Stage: {p['crop']} - {p['growth_stage']}  |  Area: {p['area_ha']} ha\n"
            f"Bounding Box [min_lon, min_lat, max_lon, max_lat]: {p['bbox_minlon_minlat_maxlon_maxlat']}\n"
            f"GeoJSON Polygon: {json.dumps(p['geojson']['coordinates'][0])}"
        ),
    )
    pdf.ln(3)

    # 2. Multi-Satellite Exposure & Stress Summary
    exp = certificate["exposure_summary"]
    _section_title("2. Multi-Satellite Exposure & Disentangled Stress Summary")
    pdf.multi_cell(
        0,
        5.5,
        _pdf_safe(
            f"Observation Window: {exp['window_days']} days (Sentinel-5P NRTI + Sentinel-2 SR Harmonized)\n"
            f"Peak Columns: NO2 = {exp['peak_no2_mol_m2']:.3e} mol/m^2 | SO2 = {exp['peak_so2_mol_m2']:.3e} mol/m^2 | "
            f"O3 = {exp['peak_o3_mol_m2']:.4f} mol/m^2 | AER_AI = {exp['peak_aer_ai']:.2f}\n"
            f"Stomatal Phytotoxicity (VSURS): Latest = {exp['latest_vsurs_score']}/100 ({exp['latest_vsurs_tier']}) | "
            f"Peak = {exp['peak_vsurs_score']}/100\n"
            f"Sentinel-2 Anomaly Deltas: NDRE = {exp['ndre_anomaly_delta']:+.4f} | NDMI = {exp['ndmi_anomaly_delta']:+.4f} | "
            f"NDVI = {exp['ndvi_anomaly_delta']:+.4f}\n"
            f"Disentangled Verdict: {exp['stress_classification']} "
            f"(Lag t-{exp['stress_optimal_lag_days']}d, r = {exp['stress_lag_correlation_r']:.3f}, "
            f"Confidence = {exp['stress_confidence_pct']}%)"
        ),
    )
    pdf.ln(3)

    # 3. Upwind Source Attribution
    src = certificate["upwind_source_attribution"]
    _section_title("3. Upwind Plume Source Attribution (2D Lagrangian/Gaussian Model)")
    eta = f"+{src['arrival_window_hours'][0]}h to +{src['arrival_window_hours'][1]}h" if src["arrival_window_hours"] else "None"
    pdf.multi_cell(
        0,
        5.5,
        _pdf_safe(
            f"Source Attribution Tag: {src['source_attribution_tag']} ({src['dominant_source_name']})\n"
            f"Intersection Probability: {src['intersection_probability'] * 100:.1f}%  |  "
            f"Arrival Window: {eta}  |  Model Confidence: {src['confidence_score']}%"
        ),
    )
    pdf.ln(3)

    # 4. OpenAQ Ground Calibration
    cal = certificate["openaq_calibration"]
    _section_title("4. OpenAQ Regional Ground-Proxy Calibration")
    pdf.multi_cell(
        0,
        5.5,
        _pdf_safe(
            f"Station: {cal['station_name']} (~{cal['proxy_distance_km']} km from parcel)  |  Matched Days: n={cal['n_samples']}\n"
            f"Trend Correlation: Pearson r = {cal['pearson_r']:.3f} (p = {cal['pearson_p']:.4g}) | "
            f"Spearman rho = {cal['spearman_rho']:.3f} | RMSE = {cal['rmse_ug_m3']} ug/m^3\n"
            f"Disclaimer: {cal['unit_disclaimer']}"
        ),
    )
    pdf.ln(3)

    # 5. Cryptographic Verification Block
    ver = certificate["verification"]
    _section_title("5. Cryptographic Tamper-Evidence Verification Block")
    pdf.set_font("Courier", "B", 8.5)
    pdf.multi_cell(
        0,
        5.0,
        _pdf_safe(
            f"Algorithm        : {ver['algorithm']}\n"
            f"Canonicalization : {ver['canonicalization']}\n"
            f"Issued UTC       : {certificate['issued_at_utc']}\n"
            f"SHA-256 Digest   : {ver['payload_sha256']}"
        ),
    )

    out = pdf.output()
    return bytes(out)


def write_exposure_certificate_files(
    certificate: Dict[str, Any],
    output_dir: Path | str,
    stem: str = "haveli_exposure_certificate",
) -> Tuple[Path, Path]:
    """Write JSON and PDF exposure certificates to output_dir and return (json_path, pdf_path)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stem}.json"
    pdf_path = out_dir / f"{stem}.pdf"

    json_path.write_text(json.dumps(certificate, indent=2, ensure_ascii=False), encoding="utf-8")
    pdf_path.write_bytes(render_certificate_pdf_bytes(certificate))
    return json_path, pdf_path
