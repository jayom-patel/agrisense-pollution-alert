"""F8: K-anonymous Extension-Officer / KVK village-level exposure aggregation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List

import pandas as pd


@dataclass(frozen=True)
class VillageAggregateRisk:
    village_cluster: str
    parcel_count: int
    mean_cpsi_score: float
    mean_vsurs_score: float
    dominant_hazard: str
    suppressed_for_k_anonymity: bool

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def aggregate_village_risks(
    parcel_records_df: pd.DataFrame,
    k_anonymity_min: int = 3,
) -> List[VillageAggregateRisk]:
    """Aggregate farm risk at village/FPO level while enforcing k-anonymity (no polygons/PII).

    Clusters with fewer than k_anonymity_min parcels are rolled into 'Haveli Fringe (Combined)'
    or flagged suppressed to prevent single-farm re-identification.
    """
    if parcel_records_df.empty:
        return []

    df = parcel_records_df.copy()
    required = {"village_cluster", "cpsi_score", "vsurs_score", "dominant_hazard"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing required columns: {required - set(df.columns)}")

    grouped = df.groupby("village_cluster", as_index=False)
    output: List[VillageAggregateRisk] = []
    small_rows: List[pd.DataFrame] = []

    for v_name, grp in grouped:
        n = len(grp)
        if n < k_anonymity_min:
            small_rows.append(grp)
            continue
        dom_haz = str(grp["dominant_hazard"].mode().iloc[0])
        output.append(
            VillageAggregateRisk(
                village_cluster=str(v_name),
                parcel_count=n,
                mean_cpsi_score=round(float(grp["cpsi_score"].mean()), 1),
                mean_vsurs_score=round(float(grp["vsurs_score"].mean()), 1),
                dominant_hazard=dom_haz,
                suppressed_for_k_anonymity=False,
            )
        )

    if small_rows:
        combined = pd.concat(small_rows, ignore_index=True)
        n_comb = len(combined)
        suppressed = n_comb < k_anonymity_min
        output.append(
            VillageAggregateRisk(
                village_cluster="Haveli Taluka Fringe (Pooled <k clusters)",
                parcel_count=n_comb,
                mean_cpsi_score=0.0 if suppressed else round(float(combined["cpsi_score"].mean()), 1),
                mean_vsurs_score=0.0 if suppressed else round(float(combined["vsurs_score"].mean()), 1),
                dominant_hazard="Suppressed (<k)" if suppressed else str(combined["dominant_hazard"].mode().iloc[0]),
                suppressed_for_k_anonymity=suppressed,
            )
        )

    output.sort(key=lambda r: r.mean_cpsi_score, reverse=True)
    return output
