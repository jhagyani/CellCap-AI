"""First-order capacity intervention scenario screening; not a network simulator."""
import numpy as np
import pandas as pd

def build_capacity_scenarios(capacity_detail: pd.DataFrame, capacity_gain_pct: float=20.0, traffic_offload_pct: float=10.0, target_prb_pct: float=80.0) -> dict:
    required={"Cell ID","Forecast peak PRB (%)","Capacity uplift required (%)"}
    if not required.issubset(capacity_detail.columns): return {"available":False,"reason":"Capacity-gap detail is missing required fields."}
    if not 0<=capacity_gain_pct<=100 or not 0<=traffic_offload_pct<=80 or not 1<=target_prb_pct<=100: return {"available":False,"reason":"Scenario inputs are outside supported ranges."}
    d=capacity_detail.copy(); d["Forecast peak PRB (%)"]=pd.to_numeric(d["Forecast peak PRB (%)"],errors="coerce"); d=d.dropna(subset=["Forecast peak PRB (%)"]).copy()
    if d.empty: return {"available":False,"reason":"No valid forecast values are available."}
    base=d["Forecast peak PRB (%)"].clip(lower=0)
    d["Baseline forecast peak PRB (%)"]=base
    d["After capacity gain PRB (%)"]=base/(1+capacity_gain_pct/100)
    d["After traffic offload PRB (%)"]=base*(1-traffic_offload_pct/100)
    d["Combined scenario PRB (%)"]=base*(1-traffic_offload_pct/100)/(1+capacity_gain_pct/100)
    d["Baseline above target (pp)"]=(base-target_prb_pct).clip(lower=0)
    d["Combined residual above target (pp)"]=(d["Combined scenario PRB (%)"]-target_prb_pct).clip(lower=0)
    d["Target achieved"]=d["Combined scenario PRB (%)"]<=target_prb_pct
    d["PRB reduction (pp)"]=base-d["Combined scenario PRB (%)"]
    d=d.sort_values(["Combined residual above target (pp)","Combined scenario PRB (%)"],ascending=False).reset_index(drop=True)
    return {"available":True,"summary":{"cells_assessed":len(d),"baseline_cells_above_target":int((base>target_prb_pct).sum()),"cells_meeting_target_after_scenario":int(d["Target achieved"].sum()),"remaining_cells_above_target":int((~d["Target achieved"]).sum()),"mean_baseline_prb_pct":float(base.mean()),"mean_combined_prb_pct":float(d["Combined scenario PRB (%)"].mean()),"capacity_gain_pct":capacity_gain_pct,"traffic_offload_pct":traffic_offload_pct,"target_prb_pct":target_prb_pct},"detail":d}
