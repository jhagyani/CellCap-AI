"""Evidence-based directional neighbor load-imbalance screening."""
from __future__ import annotations
import pandas as pd


def _active_mask(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "active", "y"})


def detect_neighbor_load_imbalance(hourly: pd.DataFrame, inventory: dict,
                                   source_prb_threshold: float = 80.0,
                                   neighbor_prb_ceiling: float = 50.0,
                                   min_prb_gap: float = 20.0) -> dict:
    """Find aligned hours where an active source neighbor is busy and target is less loaded.

    This is a screening signal only. It does not prove RF overlap, mobility feasibility,
    compatible carrier configuration, or that traffic can actually be transferred.
    """
    required = {"date", "hour", "cell_id", "dl_prb_pct"}
    if not required.issubset(hourly.columns):
        return {"available": False, "reason": "Hourly data must contain date, hour, cell_id and dl_prb_pct."}
    if not inventory or not inventory.get("available"):
        return {"available": False, "reason": "A valid site/cell inventory is required for neighbor-based screening."}
    neighbors = inventory["neighbors"].copy()
    if neighbors.empty:
        return {"available": False, "reason": "No neighbor relations are available."}
    if "Relation_Active" in neighbors:
        neighbors = neighbors.loc[_active_mask(neighbors["Relation_Active"])]
    if neighbors.empty:
        return {"available": False, "reason": "No active neighbor relations are available."}

    data = hourly[["date", "hour", "cell_id", "dl_prb_pct"]].copy()
    data["cell_id"] = data.cell_id.astype(str).str.strip()
    data["dl_prb_pct"] = pd.to_numeric(data.dl_prb_pct, errors="coerce")
    data = data.dropna(subset=["date", "hour", "dl_prb_pct"])
    # Duplicate rows should already be removed by the workbook loader; aggregate defensively.
    data = data.groupby(["date", "hour", "cell_id"], as_index=False).dl_prb_pct.mean()
    source = data.rename(columns={"cell_id": "Source_Cell_ID", "dl_prb_pct": "Source_DL_PRB_%"})
    target = data.rename(columns={"cell_id": "Neighbor_Cell_ID", "dl_prb_pct": "Neighbor_DL_PRB_%"})
    paired = neighbors[["Source_Cell_ID", "Neighbor_Cell_ID"]].merge(
        source, on="Source_Cell_ID", how="inner").merge(
        target, on=["date", "hour", "Neighbor_Cell_ID"], how="inner")
    paired["PRB_Gap_pp"] = paired["Source_DL_PRB_%"] - paired["Neighbor_DL_PRB_%"]
    hits = paired.loc[(paired["Source_DL_PRB_%"] >= source_prb_threshold) &
                      (paired["Neighbor_DL_PRB_%"] <= neighbor_prb_ceiling) &
                      (paired["PRB_Gap_pp"] >= min_prb_gap)].copy()
    if hits.empty:
        return {"available": True, "summary": {"candidate_hours": 0, "directional_pairs": 0,
                "source_cells": 0, "target_cells": 0}, "events": hits,
                "pair_summary": pd.DataFrame(), "message": "No aligned neighbor hours met all configured screening criteria."}
    hits["date"] = pd.to_datetime(hits.date).dt.strftime("%Y-%m-%d")
    hits = hits.sort_values(["date", "hour", "Source_Cell_ID", "Neighbor_Cell_ID"])
    pair_summary = (hits.groupby(["Source_Cell_ID", "Neighbor_Cell_ID"], as_index=False)
        .agg(Candidate_Hours=("PRB_Gap_pp", "size"),
             Mean_Source_PRB=("Source_DL_PRB_%", "mean"),
             Mean_Neighbor_PRB=("Neighbor_DL_PRB_%", "mean"),
             Mean_PRB_Gap_pp=("PRB_Gap_pp", "mean"),
             Max_Source_PRB=("Source_DL_PRB_%", "max")))
    pair_summary = pair_summary.sort_values(["Candidate_Hours", "Mean_PRB_Gap_pp"], ascending=False)
    summary = {"candidate_hours": int(len(hits)),
               "directional_pairs": int(hits[["Source_Cell_ID", "Neighbor_Cell_ID"]].drop_duplicates().shape[0]),
               "source_cells": int(hits.Source_Cell_ID.nunique()),
               "target_cells": int(hits.Neighbor_Cell_ID.nunique())}
    return {"available": True, "summary": summary, "events": hits,
            "pair_summary": pair_summary, "message": "Candidate imbalance windows detected."}
