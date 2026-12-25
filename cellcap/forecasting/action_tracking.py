from __future__ import annotations
import pandas as pd

TRACK_FIELDS = [
    "Cell_ID","Site_ID","Priority","Intervention category","Suggested owner role","Action window",
    "Implementation status","Intervention implemented","Implementation date","Baseline DL PRB (%)",
    "Post-action DL PRB (%)","Baseline DL user throughput (Mbps)","Post-action DL user throughput (Mbps)",
    "Engineering notes"
]

def prepare_action_tracker(plans: pd.DataFrame, saved: pd.DataFrame | None = None) -> pd.DataFrame:
    if plans is None or plans.empty:
        return pd.DataFrame(columns=TRACK_FIELDS)
    base = plans.copy()
    defaults = {
        "Implementation status":"Planned","Intervention implemented":"",
        "Implementation date":pd.NaT,"Baseline DL PRB (%)":pd.NA,"Post-action DL PRB (%)":pd.NA,
        "Baseline DL user throughput (Mbps)":pd.NA,"Post-action DL user throughput (Mbps)":pd.NA,
        "Engineering notes":""
    }
    for col,val in defaults.items():
        if col not in base.columns: base[col]=val
    if saved is not None and not saved.empty and "Cell_ID" in saved.columns:
        keep=[c for c in TRACK_FIELDS if c in saved.columns and c not in {"Site_ID","Priority","Intervention category","Suggested owner role","Action window"}]
        saved2=saved[keep].drop_duplicates("Cell_ID",keep="last")
        base=base.drop(columns=[c for c in keep if c in base.columns and c!="Cell_ID"]).merge(saved2,on="Cell_ID",how="left",suffixes=("","_saved"))
        for col in keep:
            sc=col+"_saved"
            if sc in base:
                base[col]=base[sc].combine_first(base[col]) if col!="Engineering notes" and col!="Intervention implemented" else base[sc].where(base[sc].notna() & (base[sc].astype(str)!=""),base[col])
                base=base.drop(columns=sc)
    for col in ["Baseline DL PRB (%)","Post-action DL PRB (%)","Baseline DL user throughput (Mbps)","Post-action DL user throughput (Mbps)"]:
        base[col]=pd.to_numeric(base[col],errors="coerce")
    return base[[c for c in TRACK_FIELDS if c in base.columns]]

def assess_action_impact(tracker: pd.DataFrame) -> pd.DataFrame:
    out=tracker.copy()
    out["DL PRB change (pp)"]=pd.to_numeric(out.get("Baseline DL PRB (%)"),errors="coerce")-pd.to_numeric(out.get("Post-action DL PRB (%)"),errors="coerce")
    b=pd.to_numeric(out.get("Baseline DL user throughput (Mbps)"),errors="coerce")
    p=pd.to_numeric(out.get("Post-action DL user throughput (Mbps)"),errors="coerce")
    out["DL user throughput change (%)"]=(p-b)/b.where(b!=0)*100
    def label(r):
        if pd.isna(r["DL PRB change (pp)"]) and pd.isna(r["DL user throughput change (%)"]):
            return "Awaiting post-action measurements"
        if str(r.get("Implementation status",""))!="Validated":
            return "Measurements entered · validation pending"
        return "Validated measurements recorded"
    out["Impact assessment status"]=out.apply(label,axis=1)
    return out
