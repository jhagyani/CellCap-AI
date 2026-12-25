"""Identify simultaneous multi-cell congestion windows from hourly KPI evidence."""
from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = {"date", "hour", "cell_id", "dl_prb_pct"}

def detect_congestion_hotspots(
    hourly: pd.DataFrame,
    cell_ids: list[str] | None = None,
    threshold: float = 80.0,
    min_concurrent_cells: int = 2,
) -> dict:
    """Find date/hour windows where multiple selected cells exceed a PRB threshold.

    The function uses actual hourly observations (not each cell's independently
    selected busy hour), so a hotspot means congestion is simultaneous in clock time.
    It does not infer RF adjacency or prove that cells can exchange traffic.
    """
    missing = REQUIRED_COLUMNS.difference(hourly.columns)
    if missing:
        return {"available": False, "reason": f"Hourly data is missing required columns: {', '.join(sorted(missing))}."}
    if min_concurrent_cells < 2:
        return {"available": False, "reason": "At least two concurrent cells are required to define a multi-cell hotspot."}

    data = hourly.copy()
    data["cell_id"] = data["cell_id"].astype(str)
    if cell_ids is not None:
        selected = {str(x) for x in cell_ids}
        data = data[data["cell_id"].isin(selected)].copy()
    if data.empty:
        return {"available": False, "reason": "No hourly observations are available for the selected cells."}

    data["date"] = pd.to_datetime(data["date"], errors="coerce").dt.date
    data["hour"] = pd.to_numeric(data["hour"], errors="coerce")
    data["dl_prb_pct"] = pd.to_numeric(data["dl_prb_pct"], errors="coerce")
    for col in ("dl_traffic_gb", "active_users"):
        if col not in data:
            data[col] = 0.0
        data[col] = pd.to_numeric(data[col], errors="coerce").fillna(0.0)
    data = data.dropna(subset=["date", "hour", "dl_prb_pct"])
    data = data[data["dl_prb_pct"].between(0, 100) & data["hour"].between(0, 23)]
    if data.empty:
        return {"available": False, "reason": "No valid hourly DL PRB observations remain after data-quality checks."}

    # Collapse duplicate cell/date/hour records conservatively before counting cells.
    keys = ["date", "hour", "cell_id"]
    data = data.groupby(keys, as_index=False).agg(
        dl_prb_pct=("dl_prb_pct", "mean"),
        dl_traffic_gb=("dl_traffic_gb", "mean"),
        active_users=("active_users", "mean"),
    )
    data["is_congested"] = data["dl_prb_pct"] >= float(threshold)

    event_rows = []
    for (date, hour), frame in data.groupby(["date", "hour"], sort=True):
        congested = frame[frame["is_congested"]]
        count = int(congested["cell_id"].nunique())
        if count < int(min_concurrent_cells):
            continue
        event_rows.append({
            "Date": str(date),
            "Hour": f"{int(hour):02d}:00",
            "Concurrent congested cells": count,
            "Congested cell IDs": ", ".join(sorted(congested["cell_id"].unique())),
            "Mean DL PRB (%)": float(congested["dl_prb_pct"].mean()),
            "Peak DL PRB (%)": float(congested["dl_prb_pct"].max()),
            "Combined DL traffic (GB)": float(congested["dl_traffic_gb"].sum()),
            "Combined active users": float(congested["active_users"].sum()),
        })
    events = pd.DataFrame(event_rows)
    if events.empty:
        empty = pd.DataFrame(columns=["Cell ID", "Hotspot windows", "Mean PRB during hotspot (%)", "Peak PRB (%)"])
        return {
            "available": True,
            "summary": {"hotspot_windows": 0, "cells_in_hotspots": 0, "max_concurrent_cells": 0,
                        "mean_concurrent_cells": 0.0, "threshold": float(threshold),
                        "min_concurrent_cells": int(min_concurrent_cells)},
            "events": events, "cell_summary": empty,
            "message": "No simultaneous multi-cell congestion windows were found for the selected cells and threshold."
        }

    cell_rows = []
    for cid, frame in data[data["is_congested"]].groupby("cell_id", sort=True):
        active_windows = events[
            events["Congested cell IDs"].apply(lambda value: cid in [x.strip() for x in value.split(",")])
        ]
        if active_windows.empty:
            continue
        cell_rows.append({
            "Cell ID": cid,
            "Hotspot windows": int(len(active_windows)),
            "Mean PRB during hotspot (%)": float(frame["dl_prb_pct"].mean()),
            "Peak PRB (%)": float(frame["dl_prb_pct"].max()),
            "Share of hotspot windows (%)": float(len(active_windows) / len(events) * 100.0),
        })
    cell_summary = pd.DataFrame(cell_rows).sort_values(
        ["Hotspot windows", "Peak PRB (%)"], ascending=False
    ).reset_index(drop=True)

    summary = {
        "hotspot_windows": int(len(events)),
        "cells_in_hotspots": int(cell_summary["Cell ID"].nunique()),
        "max_concurrent_cells": int(events["Concurrent congested cells"].max()),
        "mean_concurrent_cells": float(events["Concurrent congested cells"].mean()),
        "threshold": float(threshold),
        "min_concurrent_cells": int(min_concurrent_cells),
    }
    return {
        "available": True,
        "summary": summary,
        "events": events.sort_values(["Date", "Hour"]).reset_index(drop=True),
        "cell_summary": cell_summary,
        "message": None,
    }
