"""Directional-neighbor spatial congestion correlation screening."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .geospatial import haversine_km


def analyze_neighbor_spatial_correlation(cells: pd.DataFrame, neighbors: pd.DataFrame) -> dict:
    required_cells = {"Cell_ID", "Latitude", "Longitude", "Forecast peak PRB (%)"}
    required_neighbors = {"Source_Cell_ID", "Neighbor_Cell_ID", "Relation_Active"}
    if not required_cells.issubset(cells.columns) or not required_neighbors.issubset(neighbors.columns):
        return {"available": False, "reason": "Cell coordinates, forecast PRB and directional neighbor relations are required."}
    c = cells.copy()
    for col in ["Latitude", "Longitude", "Forecast peak PRB (%)"]:
        c[col] = pd.to_numeric(c[col], errors="coerce")
    c = c.dropna(subset=["Latitude", "Longitude", "Forecast peak PRB (%)"]).drop_duplicates("Cell_ID")
    idx = c.set_index(c["Cell_ID"].astype(str))
    active = neighbors[neighbors["Relation_Active"].astype(str).str.lower().isin(["yes", "true", "active", "1", "y"])].copy()
    rows = []
    for _, rel in active.iterrows():
        a, b = str(rel["Source_Cell_ID"]), str(rel["Neighbor_Cell_ID"])
        if a not in idx.index or b not in idx.index or a == b:
            continue
        aa, bb = idx.loc[a], idx.loc[b]
        distance = haversine_km(aa["Latitude"], aa["Longitude"], bb["Latitude"], bb["Longitude"])
        pa, pb = float(aa["Forecast peak PRB (%)"]), float(bb["Forecast peak PRB (%)"])
        rows.append({"Source cell": a, "Neighbor cell": b, "Distance (km)": distance,
                     "Source forecast PRB (%)": pa, "Neighbor forecast PRB (%)": pb,
                     "PRB difference (pp)": pa-pb,
                     "Distance-weighted neighbor PRB": pb / max(distance, 0.1),
                     "Spatial pattern": "Both elevated" if pa >= 80 and pb >= 80 else
                         "Source elevated / neighbor lower" if pa >= 80 and pb < 60 else
                         "Both lower" if pa < 60 and pb < 60 else "Mixed"})
    detail = pd.DataFrame(rows)
    if detail.empty:
        return {"available": True, "detail": detail, "summary": {"active_pairs": 0, "both_elevated": 0,
            "source_high_neighbor_lower": 0, "pearson_correlation": None},
            "reason": "No active directional neighbor pairs have complete forecast and coordinate data."}
    corr = detail["Source forecast PRB (%)"].corr(detail["Neighbor forecast PRB (%)"]) if len(detail) >= 2 else np.nan
    summary = {"active_pairs": int(len(detail)),
               "both_elevated": int((detail["Spatial pattern"] == "Both elevated").sum()),
               "source_high_neighbor_lower": int((detail["Spatial pattern"] == "Source elevated / neighbor lower").sum()),
               "pearson_correlation": float(corr) if pd.notna(corr) else None,
               "mean_pair_distance_km": float(detail["Distance (km)"].mean())}
    return {"available": True, "detail": detail.sort_values("PRB difference (pp)", ascending=False).reset_index(drop=True),
            "summary": summary}
