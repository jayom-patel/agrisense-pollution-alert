"""F8: Streamlit Extension-Officer / KVK K-Anonymous Community View."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from agrisense.reports.community_view import aggregate_village_risks
from src.config import HAVELI_PARCEL_PRESETS


st.set_page_config(page_title="AgriSense KVK Community View", page_icon="🏛️", layout="wide")
st.title("🏛️ Extension Officer / KVK — Anonymised Village Risk Ranking")
st.caption("Privacy-preserving (k >= 3) village/FPO aggregation — no individual farm polygons or phone numbers are exposed.")

# Sample anonymised multi-parcel register across Haveli clusters
sample_rows = []
preset_list = list(HAVELI_PARCEL_PRESETS.values())
for idx, preset in enumerate(preset_list):
    for j in range(4):
        sample_rows.append(
            {
                "village_cluster": preset.village,
                "cpsi_score": 38.0 + idx * 9.5 + j * 2.5,
                "vsurs_score": 42.0 + idx * 8.0 + j * 2.0,
                "dominant_hazard": "TOXIC_PLUME" if idx % 2 == 0 else "SMOKE_DUST_BLANKET",
            }
        )

agg = aggregate_village_risks(pd.DataFrame(sample_rows), k_anonymity_min=3)
agg_df = pd.DataFrame([a.to_dict() for a in agg])

st.dataframe(agg_df, use_container_width=True, hide_index=True)
if not agg_df.empty:
    fig = px.bar(
        agg_df,
        x="village_cluster",
        y="mean_cpsi_score",
        color="dominant_hazard",
        title="Village-Cluster Mean Phenology-Weighted Pollution Stress (PW-CPSI, Indicative)",
    )
    st.plotly_chart(fig, use_container_width=True)
