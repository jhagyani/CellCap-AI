from __future__ import annotations
import pandas as pd
from cellcap.analytics.simulator import simulate_capacity

def compare_intervention_scenarios(forecast: pd.DataFrame, threshold_pct: float,
                                   traffic_growth_pct: float = 0.0,
                                   traffic_shift_pct: float = 10.0,
                                   capacity_gain_pct: float = 10.0) -> dict:
    """Compare transparent first-order PRB sensitivities; not a network/RF simulator."""
    required={"date","predicted_bh_dl_prb_pct"}
    if forecast is None or forecast.empty or not required.issubset(forecast.columns):
        return {"available":False,"reason":"A forecast with date and predicted PRB is required."}
    if not 0 <= float(threshold_pct) <= 100:
        return {"available":False,"reason":"Threshold must be between 0 and 100%."}
    for name,value in [("traffic growth",traffic_growth_pct),("traffic shift",traffic_shift_pct),("capacity gain",capacity_gain_pct)]:
        if not -50 <= float(value) <= 100:
            return {"available":False,"reason":f"{name.title()} assumption is outside the supported range."}
    definitions=[
        ("Baseline",0.0,0.0,0.0,"Current forecast; no intervention assumption"),
        ("Traffic shift sensitivity",0.0,float(traffic_shift_pct),0.0,"Hypothetical reduction in offered load; feasibility not established"),
        ("Capacity uplift sensitivity",0.0,0.0,float(capacity_gain_pct),"Hypothetical effective capacity increase; resource availability not established"),
        ("Combined sensitivity",0.0,float(traffic_shift_pct),float(capacity_gain_pct),"Both assumptions applied together; not additive proof of benefit")
    ]
    rows=[]; curves={}
    baseline_peak=float(pd.to_numeric(forecast.predicted_bh_dl_prb_pct,errors="coerce").max())
    baseline_days=int((pd.to_numeric(forecast.predicted_bh_dl_prb_pct,errors="coerce")>=float(threshold_pct)).sum())
    for name,growth,shift,capacity,note in definitions:
        scenario=simulate_capacity(forecast,growth,shift,capacity)
        values=pd.to_numeric(scenario["scenario_prb_pct"],errors="coerce")
        risk=values>=float(threshold_pct)
        crossing=scenario.loc[risk,"date"].iloc[0] if risk.any() else None
        peak=float(values.max()); days=int(risk.sum())
        rows.append({"Scenario":name,"Traffic growth assumption (%)":growth,
                     "Traffic shift assumption (%)":shift,"Effective capacity gain assumption (%)":capacity,
                     "Peak PRB (%)":round(peak,2),"Mean PRB (%)":round(float(values.mean()),2),
                     "Days at/above threshold":days,
                     "Peak change vs baseline (pp)":round(peak-baseline_peak,2),
                     "Days above threshold avoided":baseline_days-days,
                     "First threshold crossing":crossing,
                     "Assumption / limitation":note})
        curves[name]=scenario[["date","scenario_prb_pct"]].rename(columns={"scenario_prb_pct":name})
    register=pd.DataFrame(rows)
    return {"available":True,"register":register,"curves":curves,
            "summary":{"baseline_peak":round(baseline_peak,2),"baseline_risk_days":baseline_days,
                       "best_sensitivity_peak":round(float(register["Peak PRB (%)"].min()),2),
                       "threshold_pct":float(threshold_pct)}}
