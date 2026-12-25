from __future__ import annotations
import pandas as pd

def build_optimization_action_plan(recommendations: pd.DataFrame) -> dict:
    """Convert evidence-linked investigations into structured, reviewable action plans."""
    required={"Cell_ID","Priority","Recommendation category","Engineering recommendation",
              "Supporting evidence","Suggested investigation steps","Implementation prerequisites",
              "Post-investigation validation","Expected benefit (qualitative)"}
    if recommendations is None or recommendations.empty:
        return {"available":False,"reason":"No engineering recommendations are available."}
    missing=required-set(recommendations.columns)
    if missing:
        return {"available":False,"reason":f"Recommendation register is missing fields: {', '.join(sorted(missing))}."}
    plans=[]
    for _,r in recommendations.iterrows():
        priority=str(r.get("Priority","No warning"))
        category=str(r.get("Recommendation category",""))
        persistent="persistent" in category.lower()
        diagnosis=str(r.get("Diagnosis type", r.get("Recommendation category","")))
        intervention=str(r.get("Intervention category",""))
        if priority=="P1":
            window="Immediate review · 0–3 days"
            owner="RAN Optimization Lead"
            complexity="Medium–High (assessment dependent)"
            if "site-wide" in diagnosis.lower():
                intervention="Site-level capacity and shared-resource assessment"
                tasks=[
                    "Compare busy-hour PRB, traffic and throughput across all sectors at the site.",
                    "Check whether sector peaks are simultaneous and inspect shared baseband, carrier and transmission constraints.",
                    "Separate shared-resource limitations from sector-specific RF or demand effects.",
                    "Verify spectrum, hardware and carrier headroom before preparing augmentation options.",
                    "Document evidence and obtain engineering/change approval before any intervention."
                ]
            elif "cell-localized" in diagnosis.lower():
                intervention="Cell-specific resource and RF efficiency assessment"
                tasks=[
                    "Correlate this cell's PRB with traffic, active users and DL user throughput.",
                    "Review CQI/MCS, BLER, retransmissions and RF quality where counters are available.",
                    "Inspect scheduler allocation, carrier configuration and cell-specific alarms.",
                    "Compare sector performance with same-site peers to identify localized constraints.",
                    "Prepare a cell-specific optimization or augmentation proposal only after confirming the limiting resource."
                ]
            else:
                intervention=intervention or ("Capacity and performance investigation" if persistent else "Busy-hour episode investigation")
                tasks=[
                    "Validate source KPI completeness, busy-hour alignment and forecast threshold crossing.",
                    "Correlate PRB peaks with traffic, active users, DL user throughput and RF-quality counters.",
                    "Review alarms, planned events, interference indicators and recent configuration changes.",
                    "Assess carrier/bandwidth and hardware options only after confirming the actual resource constraint.",
                    "Evaluate neighbor load only after checking mobility, coverage overlap and target-cell headroom."
                ]
            dependencies="Fresh OSS counters; RF/alarms review; site/cell inventory; spectrum and hardware inventory; vendor feature/configuration confirmation; change approval."
        elif priority=="P2":
            window="Next weekly capacity review · 4–7 days"
            owner="Capacity Planning Engineer"
            complexity="Medium (assessment dependent)"
            intervention=intervention or "Near-term optimization and augmentation options"
            tasks=[
                "Refresh KPI history and confirm forecast trend, threshold-crossing date and risk persistence.",
                "Compare this cell with same-site peers and check whether exposure is localized or shared.",
                "Correlate PRB with traffic, throughput and available RF/resource indicators.",
                "Prepare only those optimization or augmentation options supported by the observed limiting resource.",
                "Set an escalation trigger if the crossing moves into the next three days."
            ]
            dependencies="Updated KPI data; site/cell inventory; spectrum and hardware roadmap; weekly capacity review."
        elif priority=="P3":
            window="Next planning cycle"
            owner="RAN Capacity Planner"
            complexity="Medium–High (scope dependent)"
            intervention="Planned capacity review"
            tasks=[
                "Validate the forecast against the next representative KPI refresh.",
                "Review medium-term traffic trend, capacity headroom and site plans.",
                "Check spectrum, hardware, transmission and implementation dependencies.",
                "Add justified options to the capacity roadmap and define a reassessment date."
            ]
            dependencies="Updated forecast; site plans; spectrum/hardware roadmap; budget and planning inputs."
        else:
            window="Routine monitoring"
            owner="Performance Monitoring Engineer"
            complexity="Low"
            intervention="Monitor and re-baseline"
            tasks=[
                "Continue routine busy-hour KPI monitoring.",
                "Verify that the busy-hour definition and data quality remain consistent.",
                "Re-run the forecast after the next representative KPI refresh."
            ]
            dependencies="Scheduled KPI refresh; data-quality checks."
        site=r.get("Site_ID",None)
        group=r.get("Spatial group",None)
        plans.append({
            "Cell_ID":str(r["Cell_ID"]), "Site_ID":site, "Spatial group":group,
            "Priority":priority,"Action window":window,"Suggested owner role":owner,
            "Intervention category":intervention,"Diagnosis type":diagnosis,
            "Evidence coverage":str(r.get("Evidence coverage","Forecast evidence only")),
            "Assessment complexity":complexity,
            "Action plan":"\\n".join(f"{i+1}. {t}" for i,t in enumerate(tasks)),
            "Dependencies and inputs":dependencies,
            "Evidence basis":str(r["Supporting evidence"]),
            "Expected benefit (qualitative)":str(r["Expected benefit (qualitative)"]),
            "Post-action KPI validation":str(r["Post-investigation validation"]),
            "Implementation status":"Not started"
        })
    out=pd.DataFrame(plans)
    order={"P1":0,"P2":1,"P3":2,"No warning":3}
    out["_order"]=out["Priority"].map(order).fillna(4)
    out=out.sort_values(["_order","Cell_ID"]).drop(columns="_order").reset_index(drop=True)
    return {"available":True,"plans":out,"summary":{
        "actions_planned":int(len(out)),
        "immediate":int((out.Priority=="P1").sum()),
        "near_term":int((out.Priority=="P2").sum()),
        "planned":int((out.Priority=="P3").sum()),
        "monitor":int((out.Priority=="No warning").sum()),
        "sites_in_scope":int(out["Site_ID"].dropna().nunique()) if "Site_ID" in out else 0
    }}
