from __future__ import annotations
import math
import pandas as pd


def classify_early_warnings(cell_forecasts: pd.DataFrame, horizon_days: int, threshold_pct: float) -> dict:
    """Classify cell/site/geo exposure from deterministic forecast threshold crossings."""
    required = {'date', 'Cell_ID', 'predicted_bh_dl_prb_pct', 'At risk', 'Site_ID', 'Spatial group'}
    if not required.issubset(cell_forecasts.columns):
        return {'available': False, 'reason': 'Forecast register is missing required cell or inventory fields.'}
    if horizon_days not in (7, 14, 28):
        return {'available': False, 'reason': 'Horizon must be 7, 14 or 28 days.'}
    d = cell_forecasts.copy()
    d['date'] = pd.to_datetime(d['date'])
    d['At risk'] = d['predicted_bh_dl_prb_pct'].astype(float) >= float(threshold_pct)
    start = d['date'].min()
    rows = []
    for cid, g in d.groupby('Cell_ID'):
        g = g.sort_values('date')
        risk = g[g['At risk']]
        count = int(len(risk))
        first = None if risk.empty else risk['date'].iloc[0]
        lead = None if first is None else int((first - start).days + 1)
        persistence = count / max(1, len(g))
        if count == 0:
            category = 'No forecast threshold crossing'
            urgency = 'No warning'
        elif lead <= 3:
            category, urgency = 'Immediate', 'P1'
        elif lead <= 7:
            category, urgency = 'Near-term', 'P2'
        else:
            category, urgency = 'Planned', 'P3'
        persistent = count >= max(3, math.ceil(horizon_days * 0.5))
        peak = float(g['predicted_bh_dl_prb_pct'].max())
        severity = min(100.0, max(0.0, (peak - threshold_pct) / max(1.0, 100.0-threshold_pct) * 100.0))
        lead_score = 0.0 if lead is None else max(0.0, 100.0 * (1 - (lead-1)/max(1,horizon_days)))
        score = round(0.4*lead_score + 0.35*(100*persistence) + 0.25*severity, 1)
        rows.append({'Cell_ID': str(cid), 'First threshold crossing': first,
                     'Days until first crossing': lead, 'Risk days': count,
                     'Risk persistence (%)': round(100*persistence,1),
                     'Persistent risk': 'Yes' if persistent else ('No' if count else 'Not applicable'),
                     'Peak forecast PRB (%)': round(peak,2), 'Warning category': category,
                     'Priority': urgency, 'Early-warning score': score})
    cell = pd.DataFrame(rows).sort_values(['Early-warning score','Peak forecast PRB (%)'], ascending=False).reset_index(drop=True)
    def group_summary(group_col, label):
        out=[]
        for name,g in d.groupby(group_col, dropna=True):
            wide=g.pivot_table(index='date',columns='Cell_ID',values='predicted_bh_dl_prb_pct',aggfunc='first')
            at=wide.ge(float(threshold_pct))
            count=int(at.sum(axis=1).max())
            share=float(at.sum(axis=1).div(at.notna().sum(axis=1).clip(lower=1)).max()*100)
            anyday=at.any(axis=1)
            crossing=anyday[anyday].index.min() if anyday.any() else None
            lead=None if crossing is None else int((crossing-start).days+1)
            risk_days=int(anyday.sum())
            persistent=risk_days >= max(3, math.ceil(horizon_days*0.5))
            peak=float(wide.max().max())
            if lead is None: category,priority='No forecast threshold crossing','No warning'
            elif lead<=3: category,priority='Immediate','P1'
            elif lead<=7: category,priority='Near-term','P2'
            else: category,priority='Planned','P3'
            out.append({label:str(name),'Cells assessed':int(wide.shape[1]),'First group threshold crossing':crossing,
                        'Days until first crossing':lead,'Days with any cell at risk':risk_days,
                        'Peak at-risk cells':count,'Peak at-risk share (%)':round(share,1),
                        'Persistent group risk':'Yes' if persistent else ('No' if risk_days else 'Not applicable'),
                        'Maximum forecast PRB (%)':round(peak,2),'Warning category':category,'Priority':priority})
        return pd.DataFrame(out).sort_values(['Days until first crossing','Peak at-risk share (%)'],na_position='last')
    site = group_summary('Site_ID','Site_ID')
    geo = group_summary('Spatial group','Spatial group')
    return {'available':True,'cell_warnings':cell,'site_warnings':site,'cluster_warnings':geo,
            'summary':{'cells_with_warning':int((cell['Priority']!='No warning').sum()),
                       'immediate_cells':int((cell['Priority']=='P1').sum()),
                       'near_term_cells':int((cell['Priority']=='P2').sum()),
                       'planned_cells':int((cell['Priority']=='P3').sum()),
                       'persistent_cells':int((cell['Persistent risk']=='Yes').sum())}}
