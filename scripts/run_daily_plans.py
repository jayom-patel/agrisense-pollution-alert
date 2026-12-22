"""Scheduled daily job producing a verified JSON plan per registered Haveli parcel."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.main import PlanRequest, generate_plot_plan
from src.config import HAVELI_PARCEL_PRESETS, bbox_to_geojson_polygon, get_settings


def run_daily_batch(output_dir: Path | None = None, prefer_live: bool = False, lang: str = "mr") -> list[Path]:
    settings = get_settings()
    out_root = output_dir or (settings.data_dir / "daily_plans")
    out_root.mkdir(parents=True, exist_ok=True)
    today_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    written: list[Path] = []
    for key, preset in HAVELI_PARCEL_PRESETS.items():
        req = PlanRequest(
            geojson=bbox_to_geojson_polygon(preset.bbox),
            crop=preset.default_crop,
            growth_stage=preset.default_stage,
            language=lang,
            prefer_live=prefer_live,
        )
        result = generate_plot_plan(req)
        slug = "".join(ch if ch.isalnum() else "_" for ch in key.lower()).strip("_")
        out_file = out_root / f"{today_tag}_{slug}.json"
        out_file.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        written.append(out_file)
    return written


if __name__ == "__main__":
    files = run_daily_batch()
    for p in files:
        print(f"Generated daily plan: {p}")
