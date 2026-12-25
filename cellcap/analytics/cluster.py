"""Transparent multi-cell cluster summaries and sensitivity scenarios."""
import numpy as np
import pandas as pd

def build_cluster_summary(busy_hour, forecasts, results, cell_ids, threshold=80.0):
    ids=[str(x) for x in cell_ids]
    selected=results[results.cell_id.astype(str).isin(ids)]
    if selected.empty: return {'available':False,'reason':'No selected cells have eligible forecast results.'}
    latest=busy_hour[busy_hour.cell_id.astype(str).isin(ids)].sort_values('date').groupby('cell_id',as_index=False).tail(1)
    rows=[]
    for cid in ids:
        if cid not in forecasts: continue
        _,fc,ev,_=forecasts[cid]
        rr=selected[selected.cell_id.astype(str)==cid]
        lr=latest[latest.cell_id.astype(str)==cid]
        if rr.empty: continue
        rows.append({'Cell ID':cid,'Technology':str(lr.technology.iloc[-1]) if len(lr) and 'technology' in lr else str(rr.technology.iloc[0]),
            'Latest BH DL PRB (%)':float(lr.bh_dl_prb_pct.iloc[-1]) if len(lr) else np.nan,
            'Latest BH traffic (GB)':float(lr.bh_dl_traffic_gb.iloc[-1]) if len(lr) else np.nan,
            'Active users':float(lr.bh_active_users.iloc[-1]) if len(lr) else np.nan,
            'Forecast peak PRB (%)':float(fc.predicted_bh_dl_prb_pct.max()),
            'Forecast days >= threshold':int((fc.predicted_bh_dl_prb_pct>=threshold).sum()),
            'Risk':str(rr.risk.iloc[0]),'Priority score':float(rr.optimization_priority_score.iloc[0]),
            'Selected model':str(ev.get('selected_model','N/A'))})
    detail=pd.DataFrame(rows)
    if detail.empty: return {'available':False,'reason':'No selected cells have forecast detail.'}
    sm={'cells':len(detail),'high_risk':int((detail.Risk=='High').sum()),
        'watch':int((detail.Risk=='Watch').sum()),'low':int((detail.Risk=='Low').sum()),
        'latest_total_traffic_gb':float(detail['Latest BH traffic (GB)'].sum()),
        'latest_total_active_users':float(detail['Active users'].sum()),
        'mean_latest_prb':float(detail['Latest BH DL PRB (%)'].mean()),
        'mean_forecast_peak_prb':float(detail['Forecast peak PRB (%)'].mean()),
        'cells_forecast_over_threshold':int((detail['Forecast days >= threshold']>0).sum()),
        'max_forecast_peak_prb':float(detail['Forecast peak PRB (%)'].max()),'threshold':float(threshold)}
    return {'available':True,'summary':sm,'detail':detail.sort_values(['Priority score','Forecast peak PRB (%)'],ascending=False).reset_index(drop=True)}

def build_cluster_scenario(forecasts, cell_ids, traffic_growth_pct=0, traffic_shift_pct=0, capacity_gain_pct=0, threshold=80):
    """First-order sensitivity; offered-load reduction is not a modeled inter-cell transfer."""
    factor=max(0,1+float(traffic_growth_pct)/100-float(traffic_shift_pct)/100)/(1+float(capacity_gain_pct)/100)
    rows=[]
    for cid in map(str,cell_ids):
        if cid not in forecasts: continue
        _,fc,_,_=forecasts[cid]
        base=float(pd.to_numeric(fc.predicted_bh_dl_prb_pct,errors='coerce').max())
        val=float(np.clip(base*factor,0,100))
        rows.append({'Cell ID':cid,'Baseline forecast peak PRB (%)':base,'Scenario peak PRB (%)':val,
                     'Change (pp)':val-base,'Scenario threshold breach':bool(val>=threshold)})
    return pd.DataFrame(rows).sort_values('Scenario peak PRB (%)',ascending=False).reset_index(drop=True) if rows else pd.DataFrame()
