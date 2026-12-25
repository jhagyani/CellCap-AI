import pandas as pd
from cellcap.analytics.scenario_planner import build_capacity_scenarios
def test_capacity_gain_reduces_prb_to_target():
 d=pd.DataFrame({"Cell ID":["A"],"Forecast peak PRB (%)":[100],"Capacity uplift required (%)":[25]})
 r=build_capacity_scenarios(d,25,0,80); assert r["available"]; assert r["detail"].iloc[0]["Combined scenario PRB (%)"]==80
def test_combined_scenario():
 d=pd.DataFrame({"Cell ID":["A"],"Forecast peak PRB (%)":[100],"Capacity uplift required (%)":[25]})
 r=build_capacity_scenarios(d,25,20,80); assert round(r["detail"].iloc[0]["Combined scenario PRB (%)"],2)==64
def test_invalid_scenario_rejected():
 d=pd.DataFrame({"Cell ID":["A"],"Forecast peak PRB (%)":[90],"Capacity uplift required (%)":[12]})
 assert not build_capacity_scenarios(d,120,0,80)["available"]
