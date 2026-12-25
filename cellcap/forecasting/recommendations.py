from __future__ import annotations
import numpy as np
import pandas as pd

def _trend_label(values: pd.Series) -> tuple[str, float]:
    y = pd.to_numeric(values, errors="coerce").dropna().astype(float)
    if len(y) < 3:
        return "Insufficient trend history", float("nan")
    slope = float(np.polyfit(np.arange(len(y), dtype=float), y.to_numpy(), 1)[0])
    label = "Rising" if slope > 0.25 else "Falling" if slope < -0.25 else "Stable"
    return label, slope

def build_engineering_recommendations(early_warnings: dict, cell_forecasts: pd.DataFrame | None = None) -> dict:
    """Build context-aware, evidence-linked investigations from forecast and inventory context.

    This module intentionally does not infer traffic growth, RF impairment, spectrum
    shortage, or a verified root cause unless those measurements are actually supplied.
    """
    if not early_warnings or not early_warnings.get("available"):
        return {"available": False, "reason": "A valid early-warning analysis is required."}
    cells = early_warnings.get("cell_warnings")
    if cells is None or cells.empty:
        return {"available": False, "reason": "No cell-level warning records are available."}
    forecast = pd.DataFrame() if cell_forecasts is None else cell_forecasts.copy()
    if not forecast.empty:
        forecast["Cell_ID"] = forecast["Cell_ID"].astype(str)
        if "date" in forecast.columns:
            forecast["date"] = pd.to_datetime(forecast["date"])
    metadata = {}
    if not forecast.empty:
        cols = [c for c in ["Cell_ID", "Site_ID", "Spatial group", "Latitude", "Longitude"] if c in forecast.columns]
        if "Cell_ID" in cols:
            metadata = forecast[cols].drop_duplicates("Cell_ID").set_index("Cell_ID").to_dict("index")
    rows = []
    for _, r in cells.iterrows():
        cid = str(r.get("Cell_ID", ""))
        priority = str(r.get("Priority", "No warning"))
        persistent = str(r.get("Persistent risk", "No")) == "Yes"
        risk_days = int(r.get("Risk days", 0) or 0)
        peak = float(r.get("Peak forecast PRB (%)", 0) or 0)
        lead = r.get("Days until first crossing")
        score = float(r.get("Early-warning score", 0) or 0)
        m = metadata.get(cid, {})
        has_daily_forecast = {"date", "predicted_bh_dl_prb_pct"}.issubset(forecast.columns)
        g = forecast[forecast["Cell_ID"] == cid].sort_values("date") if has_daily_forecast else pd.DataFrame()
        trend, slope = _trend_label(g["predicted_bh_dl_prb_pct"]) if not g.empty else ("Unavailable", float("nan"))
        median_prb = float(g["predicted_bh_dl_prb_pct"].median()) if not g.empty else float("nan")
        threshold = float(g.attrs.get("screening_threshold", 80)) if not g.empty else 80.0
        # Co-occurrence is calculated only among cells sharing a validated Site_ID.
        site_id = m.get("Site_ID")
        concurrent = 0
        site_cells = 0
        concurrent_share = float("nan")
        if site_id is not None and not pd.isna(site_id) and not g.empty and {"Site_ID","At risk"}.issubset(forecast.columns):
            sg = forecast[forecast["Site_ID"].astype(str) == str(site_id)]
            site_cells = int(sg["Cell_ID"].nunique())
            if site_cells:
                concurrent_by_date = sg.groupby("date")["At risk"].sum()
                concurrent = int(concurrent_by_date.max()) if len(concurrent_by_date) else 0
                concurrent_share = round(100*concurrent/max(1,site_cells),1)
        if priority == "No warning":
            diagnosis = "No forecast threshold crossing"
            category = "Monitor"
            evidence = "The forecast remains below the configured DL PRB threshold over the selected horizon."
            recommendation = "Continue routine monitoring; re-baseline after the next representative KPI refresh."
            actions = "Track busy-hour PRB and throughput; confirm data quality and busy-hour consistency; re-run the forecast after the next KPI refresh."
            prerequisites = "Maintain consistent KPI definitions and representative busy-hour data."
            validation = "Confirm no threshold crossing and no deterioration in throughput, accessibility or retainability."
            benefit = "Avoids unnecessary intervention while retaining early visibility."
            intervention = "Routine monitoring"
        else:
            if persistent and concurrent_share == 100:
                diagnosis = "Sustained site-wide forecast resource pressure"
                evidence = f"{risk_days} of forecast days at risk; peak {peak:.1f}% PRB; all {site_cells} cells mapped to {site_id} are simultaneously at risk on at least one forecast day (peak co-occurrence {concurrent}/{site_cells})."
                recommendation = f"Prioritize a site-level capacity and performance assessment at {site_id}; verify whether shared site resources or independent sector demand explain the concurrent forecast pressure before selecting an intervention."
                intervention = "Site-level capacity and shared-resource assessment"
                actions = "Compare per-sector PRB, traffic and throughput by busy hour; check whether sectors peak simultaneously; inspect shared baseband, carrier and transmission constraints; compare spectrum and hardware headroom; assess each sector's RF quality before proposing augmentation."
            elif persistent and concurrent_share > 0:
                diagnosis = "Persistent cell pressure with partial site co-occurrence"
                evidence = f"{risk_days} forecast risk days; peak {peak:.1f}% PRB; up to {concurrent}/{site_cells} cells at {site_id} are concurrently at risk ({concurrent_share:.1f}% peak co-occurrence)."
                recommendation = f"Investigate {cid} as a persistent capacity hotspot and compare its busy-hour profile with other sectors at {site_id}; determine whether pressure is localized or part of a wider site constraint."
                intervention = "Sector-level versus site-level capacity assessment"
                actions = "Compare sector PRB and throughput within the site; inspect traffic distribution and carrier utilization; review RF quality and alarms; check shared resource headroom; assess candidate capacity options only after confirming the limiting resource."
            elif persistent:
                diagnosis = "Persistent cell-localized forecast pressure"
                evidence = f"{risk_days} forecast risk days; peak {peak:.1f}% PRB; no validated same-site co-occurrence evidence is available."
                recommendation = f"Prioritize a cell-specific resource and RF efficiency investigation for {cid}; do not assume a site-wide capacity shortage from this cell forecast alone."
                intervention = "Cell-specific resource and RF efficiency assessment"
                actions = "Correlate PRB with cell traffic and user throughput; inspect CQI/MCS, BLER and retransmission indicators if available; review scheduler/resource allocation; verify carrier configuration and cell-specific alarms."
            elif risk_days:
                diagnosis = "Intermittent forecast threshold exposure"
                evidence = f"{risk_days} forecast risk days; peak {peak:.1f}% PRB; trend {trend.lower()} ({slope:+.2f} percentage points/day where measurable)."
                recommendation = f"Investigate the timing and repeatability of forecast peaks for {cid} before proposing permanent capacity expansion; correlate peaks with busy-hour traffic, events and RF conditions."
                intervention = "Busy-hour episode and demand correlation"
                actions = "Identify forecast risk dates and matching historical busy hours; correlate PRB with traffic, active users and throughput; review alarms, events and RF indicators; check whether peaks are repeatable."
            else:
                diagnosis = "Forecast exposure not established"
                evidence = "No forecast risk days were recorded."
                recommendation = "Continue routine monitoring and re-evaluate after the next representative KPI refresh."
                intervention = "Routine monitoring"
                actions = "Track PRB, traffic and throughput; refresh forecast with new data."
            if priority == "P1" and persistent:
                category = "Immediate · persistent capacity pressure"
            elif priority == "P1":
                category = "Immediate · intermittent congestion"
            elif priority == "P2":
                category = "Near-term · intermittent forecast exposure"
            else:
                category = "Planned capacity review"
            prerequisites = "Validate live OSS counters, busy-hour alignment, RF measurements, carrier/spectrum availability, hardware/baseband constraints and relevant alarms. Site co-occurrence is descriptive and does not prove a shared bottleneck."
            validation = "Compare DL PRB, DL user throughput, traffic, active users, accessibility and retainability against a matched pre-intervention baseline and equivalent busy-hour window."
            benefit = "Improves intervention selection by separating persistent site-wide pressure from cell-localized or intermittent forecast exposure; actual gain requires measured validation."
        coverage = ["Forecast PRB trajectory", "Threshold-crossing timing", "Risk persistence"]
        if not g.empty: coverage.append("Forecast trend")
        if site_id is not None and not pd.isna(site_id): coverage.append("Site membership")
        if site_cells: coverage.append("Same-site co-occurrence")
        rows.append({
            "Cell_ID":cid,"Site_ID":site_id,"Spatial group":m.get("Spatial group"),
            "Priority":priority,"Recommendation category":category,
            "Diagnosis type":diagnosis,"Evidence coverage":", ".join(coverage),
            "Forecast trend":trend,"Forecast PRB slope (pp/day)":None if pd.isna(slope) else round(slope,3),
            "Median forecast PRB (%)":None if pd.isna(median_prb) else round(median_prb,2),
            "Same-site cells assessed":site_cells,"Peak same-site concurrent at-risk cells":concurrent,
            "Peak same-site co-occurrence (%)":concurrent_share,
            "Days until first crossing":lead,"Risk days":risk_days,
            "Peak forecast PRB (%)":round(peak,2),"Early-warning score":round(score,1),
            "Engineering recommendation":recommendation,"Suggested investigation steps":actions,
            "Supporting evidence":evidence,"Implementation prerequisites":prerequisites,
            "Post-investigation validation":validation,"Expected benefit (qualitative)":benefit,
            "Intervention category":intervention
        })
    out = pd.DataFrame(rows).sort_values(["Early-warning score","Peak forecast PRB (%)"],ascending=False).reset_index(drop=True)
    return {"available":True,"recommendations":out,
        "summary":{"cells_reviewed":int(len(out)),"immediate":int((out.Priority=="P1").sum()),
        "near_term":int((out.Priority=="P2").sum()),"planned":int((out.Priority=="P3").sum()),
        "monitor":int((out.Priority=="No warning").sum()),
        "diagnosis_types":int(out["Diagnosis type"].nunique())}}
