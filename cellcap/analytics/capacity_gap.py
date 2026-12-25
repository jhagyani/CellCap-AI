"""Forecast-led first-order cell capacity gap screening.

Estimates the effective capacity uplift required to keep forecast DL PRB at or
below a planning target. It is a utilization-equivalent estimate, not a radio
capacity/Mbps prediction or a vendor-specific dimensioning calculation.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def estimate_capacity_gap(cluster_detail: pd.DataFrame, target_prb_pct: float = 80.0,
                          inventory: dict | None = None) -> dict:
    required = {"Cell ID", "Forecast peak PRB (%)", "Latest BH traffic (GB)"}
    if not required.issubset(cluster_detail.columns):
        return {"available": False, "reason": "Cluster forecast detail is missing required capacity fields."}
    if not 1 <= float(target_prb_pct) <= 100:
        return {"available": False, "reason": "Target PRB must be between 1% and 100%."}
    data = cluster_detail.copy()
    data["Forecast peak PRB (%)"] = pd.to_numeric(data["Forecast peak PRB (%)"], errors="coerce")
    data["Latest BH traffic (GB)"] = pd.to_numeric(data["Latest BH traffic (GB)"], errors="coerce")
    data = data.dropna(subset=["Forecast peak PRB (%)"]).copy()
    if data.empty:
        return {"available": False, "reason": "No valid forecast peak PRB values are available."}
    data["Forecast peak PRB (%)"] = data["Forecast peak PRB (%)"].clip(lower=0)
    data["Target PRB (%)"] = float(target_prb_pct)
    data["Capacity uplift required (%)"] = np.maximum(
        0.0, (data["Forecast peak PRB (%)"] / float(target_prb_pct) - 1.0) * 100.0)
    data["Estimated additional BH traffic headroom (GB)"] = np.where(
        data["Latest BH traffic (GB)"].notna(),
        np.maximum(0.0, data["Latest BH traffic (GB)"] *
                   (data["Forecast peak PRB (%)"] / float(target_prb_pct) - 1.0)), np.nan)
    data["Capacity gap status"] = np.select(
        [data["Forecast peak PRB (%)"] >= 95, data["Forecast peak PRB (%)"] > target_prb_pct],
        ["Critical", "Gap identified"], default="Within target")
    if inventory and inventory.get("available") and "cells" in inventory:
        cells = inventory["cells"].copy()
        keep = [c for c in ["Cell_ID", "Site_ID", "Technology", "Band", "Bandwidth_MHz"] if c in cells]
        if "Cell_ID" in keep:
            data = data.merge(cells[keep].drop_duplicates("Cell_ID"),
                              left_on="Cell ID", right_on="Cell_ID", how="left")
            data = data.drop(columns=["Cell_ID"], errors="ignore")
            if "Site_ID" in data:
                data = data.rename(columns={"Site_ID": "Site ID"})
    data = data.sort_values(["Capacity uplift required (%)", "Forecast peak PRB (%)"],
                            ascending=False).reset_index(drop=True)
    data.insert(0, "Capacity priority", np.arange(1, len(data) + 1))
    summary = {
        "cells_assessed": int(len(data)),
        "cells_with_gap": int((data["Capacity uplift required (%)"] > 0).sum()),
        "critical_cells": int((data["Capacity gap status"] == "Critical").sum()),
        "max_capacity_uplift_pct": float(data["Capacity uplift required (%)"].max()),
        "mean_capacity_uplift_pct": float(data["Capacity uplift required (%)"].mean()),
        "target_prb_pct": float(target_prb_pct),
    }
    return {"available": True, "summary": summary, "detail": data}
