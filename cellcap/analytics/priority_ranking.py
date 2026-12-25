"""Transparent multi-evidence engineering priority ranking for cells."""
from __future__ import annotations
import numpy as np
import pandas as pd


def rank_capacity_priorities(capacity_detail: pd.DataFrame, hotspot_result: dict | None = None,
                             imbalance_result: dict | None = None, planning_target_prb: float = 80.0) -> dict:
    required = {"Cell ID", "Forecast peak PRB (%)", "Capacity uplift required (%)"}
    if not required.issubset(capacity_detail.columns):
        return {"available": False, "reason": "Capacity-gap detail is missing required ranking fields."}
    if not 1 <= float(planning_target_prb) <= 100:
        return {"available": False, "reason": "Planning target must be between 1% and 100%."}
    d = capacity_detail.copy()
    d["Cell ID"] = d["Cell ID"].astype(str)
    d["Forecast peak PRB (%)"] = pd.to_numeric(d["Forecast peak PRB (%)"], errors="coerce")
    d["Capacity uplift required (%)"] = pd.to_numeric(d["Capacity uplift required (%)"], errors="coerce").fillna(0).clip(lower=0)
    d = d.dropna(subset=["Forecast peak PRB (%)"]).copy()
    if d.empty:
        return {"available": False, "reason": "No valid cell forecast records are available for ranking."}
    # Components are bounded 0–100 and intentionally visible in the output.
    d["Congestion severity score"] = (d["Forecast peak PRB (%)"].clip(lower=0) / 100 * 100).clip(0, 100)
    d["Capacity gap score"] = (d["Capacity uplift required (%)"] / 50 * 100).clip(0, 100)
    hot_counts = {}
    if hotspot_result and hotspot_result.get("available"):
        hs = hotspot_result.get("cell_summary")
        if isinstance(hs, pd.DataFrame) and not hs.empty:
            cell_col = next((c for c in ["Cell_ID", "Cell ID", "cell_id"] if c in hs.columns), None)
            count_col = next((c for c in ["Hotspot_Windows", "Hotspot Windows", "Occurrences", "Hotspot_Count"] if c in hs.columns), None)
            if cell_col and count_col:
                hot_counts = dict(zip(hs[cell_col].astype(str), pd.to_numeric(hs[count_col], errors="coerce").fillna(0)))
    d["Hotspot recurrence count"] = d["Cell ID"].map(hot_counts).fillna(0).astype(float)
    max_hot = float(d["Hotspot recurrence count"].max())
    d["Hotspot persistence score"] = (d["Hotspot recurrence count"] / max_hot * 100) if max_hot > 0 else 0.0
    imbalance_counts = {}
    if imbalance_result and imbalance_result.get("available"):
        ev = imbalance_result.get("events")
        if isinstance(ev, pd.DataFrame) and not ev.empty and "Source_Cell_ID" in ev.columns:
            imbalance_counts = ev.groupby(ev["Source_Cell_ID"].astype(str)).size().to_dict()
    d["Neighbor imbalance candidate hours"] = d["Cell ID"].map(imbalance_counts).fillna(0).astype(float)
    max_imb = float(d["Neighbor imbalance candidate hours"].max())
    d["Neighbor imbalance score"] = (d["Neighbor imbalance candidate hours"] / max_imb * 100) if max_imb > 0 else 0.0
    # Weights: forecast severity 30%, capacity gap 35%, hotspot persistence 20%,
    # directional neighbor imbalance 15%. Missing optional evidence contributes zero.
    d["Engineering priority score"] = (
        0.30*d["Congestion severity score"] + 0.35*d["Capacity gap score"] +
        0.20*d["Hotspot persistence score"] + 0.15*d["Neighbor imbalance score"]
    ).round(1)
    d["Priority tier"] = np.select([d["Engineering priority score"] >= 75, d["Engineering priority score"] >= 50],
                                   ["P1 – Immediate review", "P2 – High priority"], default="P3 – Monitor")
    d = d.sort_values(["Engineering priority score", "Forecast peak PRB (%)", "Capacity uplift required (%)"],
                      ascending=False).reset_index(drop=True)
    d.insert(0, "Engineering priority rank", np.arange(1, len(d)+1))
    summary = {"cells_ranked": int(len(d)), "p1_cells": int((d["Priority tier"] == "P1 – Immediate review").sum()),
               "p2_cells": int((d["Priority tier"] == "P2 – High priority").sum()),
               "p3_cells": int((d["Priority tier"] == "P3 – Monitor").sum()),
               "top_priority_score": float(d["Engineering priority score"].max()),
               "weights": {"congestion_severity": 30, "capacity_gap": 35, "hotspot_persistence": 20, "neighbor_imbalance": 15}}
    return {"available": True, "summary": summary, "detail": d}
