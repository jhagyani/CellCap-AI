import pandas as pd

def simulate_capacity(forecast, traffic_growth_pct=0.0, traffic_shift_pct=0.0, capacity_gain_pct=0.0):
    # Transparent first-order scenario: PRB scales with traffic and inversely with effective capacity.
    traffic_factor=1+traffic_growth_pct/100-traffic_shift_pct/100
    capacity_factor=1+capacity_gain_pct/100
    factor=traffic_factor/capacity_factor
    out=forecast.copy()
    out['scenario_prb_pct']=(out.predicted_bh_dl_prb_pct*factor).clip(0,100)
    out['change_pp']=out.scenario_prb_pct-out.predicted_bh_dl_prb_pct
    return out
