"""Strict provenance, confidence, and missing/stale data contracts for AgriSense."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Literal, Optional


ProvenanceType = Literal["measured", "satellite-modelled", "inferred"]
ConfidenceType = Literal["high", "medium", "low", "unknown"]
FreshnessType = Literal["fresh", "stale", "missing"]


@dataclass(frozen=True)
class ProvenanceMeta:
    provenance: ProvenanceType
    confidence: ConfidenceType
    freshness: FreshnessType
    source_name: str
    note: str = ""

    def badge_text(self) -> str:
        return f"{self.provenance} | conf: {self.confidence} | {self.freshness}"

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def map_source_to_provenance(raw_provenance: str) -> ProvenanceMeta:
    """Map ingestion provenance strings into strict measured / satellite-modelled / inferred tags."""
    tag = (raw_provenance or "").strip().lower()
    if tag in {"live", "openaq_live", "measured"}:
        if "openaq" in tag:
            return ProvenanceMeta("measured", "high", "fresh", "OpenAQ ground station")
        return ProvenanceMeta("satellite-modelled", "medium", "fresh", "Google Earth Engine / Open-Meteo")
    if tag in {"live_open_meteo", "live_nasa_power"}:
        return ProvenanceMeta("satellite-modelled", "high", "fresh", raw_provenance)
    if tag in {"cached", "prior_registry"}:
        return ProvenanceMeta("inferred", "medium", "stale", f"Cached local dataset ({raw_provenance})")
    if tag in {"missing", "unknown"}:
        return ProvenanceMeta(
            "inferred",
            "unknown",
            "missing",
            "Unavailable",
            note="Missing reading means unknown, never clean.",
        )
    return ProvenanceMeta(
        "inferred",
        "low",
        "stale",
        f"Offline synthetic fallback ({raw_provenance})",
        note="Synthetic fallback active; verify with live satellite/ground feeds.",
    )


def format_metric_with_provenance(
    value: Optional[float],
    unit: str,
    meta: ProvenanceMeta,
    precision: int = 2,
) -> str:
    """Format a farmer-facing number with mandatory provenance & confidence; never mask missing as zero."""
    if value is None or meta.freshness == "missing" or meta.confidence == "unknown":
        return f"Unknown ({meta.provenance}, confidence: unknown)"
    return f"{value:.{precision}f} {unit} [{meta.provenance} | {meta.confidence} confidence]"
