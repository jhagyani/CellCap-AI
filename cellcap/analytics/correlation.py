"""Transparent KPI relationship and peer benchmarking helpers for CellCap AI."""
from __future__ import annotations
import numpy as np
import pandas as pd

KPI_COLUMNS = {
    'DL PRB (%)': 'bh_dl_prb_pct',
    'DL traffic (GB)': 'bh_dl_traffic_gb',
    'Active users': 'bh_active_users',
    'DL user throughput (Mbps)': 'bh_dl_throughput_mbps',
    'UL PRB (%)': 'bh_ul_prb_pct',
}

def _safe_corr(a: pd.Series, b: pd.Series, min_pairs: int = 8) -> tuple[float, int]:
    pair = pd.concat([pd.to_numeric(a, errors='coerce'), pd.to_numeric(b, errors='coerce')], axis=1).dropna()
    if len(pair) < min_pairs or pair.iloc[:, 0].nunique() < 2 or pair.iloc[:, 1].nunique() < 2:
        return float('nan'), int(len(pair))
    return float(pair.iloc[:, 0].corr(pair.iloc[:, 1])), int(len(pair))

def analyze_kpi_relationships(history: pd.DataFrame) -> dict:
    """Return descriptive Pearson relationships; never infer causality."""
    pairs = [
        ('DL PRB (%)', 'DL traffic (GB)', 'bh_dl_prb_pct', 'bh_dl_traffic_gb'),
        ('DL PRB (%)', 'Active users', 'bh_dl_prb_pct', 'bh_active_users'),
        ('DL PRB (%)', 'DL user throughput (Mbps)', 'bh_dl_prb_pct', 'bh_dl_throughput_mbps'),
        ('DL traffic (GB)', 'Active users', 'bh_dl_traffic_gb', 'bh_active_users'),
        ('DL traffic (GB)', 'DL user throughput (Mbps)', 'bh_dl_traffic_gb', 'bh_dl_throughput_mbps'),
    ]
    rows=[]
    for left, right, a, b in pairs:
        if a in history and b in history:
            corr, n = _safe_corr(history[a], history[b])
            rows.append({'KPI A': left, 'KPI B': right, 'Pearson r': corr, 'Valid pairs': n,
                         'Relationship': ('Positive' if corr >= .3 else 'Negative' if corr <= -.3 else 'Weak / no clear linear relationship') if pd.notna(corr) else 'Insufficient variation/data'})
    return {'pairs': pd.DataFrame(rows)}

def build_peer_context(busy_hour: pd.DataFrame, cell_id: str) -> dict:
    """Compare cell with same-technology peers; use same-site cohort when available.

    Same-site membership is a metadata cohort, not proof of RF adjacency or a neighbor relation.
    """
    current = busy_hour[busy_hour.cell_id.astype(str) == str(cell_id)].copy().sort_values('date')
    if current.empty:
        return {'available': False, 'reason': 'Cell not found in busy-hour data.'}
    latest = current.iloc[-1]
    tech = str(latest.get('technology', 'Unknown'))
    peers = busy_hour[(busy_hour.cell_id.astype(str) != str(cell_id)) & (busy_hour.technology.astype(str) == tech)].copy()
    cohort = 'same-technology cells'
    site = latest.get('site_id')
    if pd.notna(site) and 'site_id' in peers and peers.site_id.notna().any():
        same_site = peers[peers.site_id.astype(str) == str(site)]
        if len(same_site):
            peers = same_site
            cohort = 'same-site cells (not verified RF neighbors)'
    if peers.empty:
        return {'available': False, 'reason': 'No comparable peer cells were found.', 'cohort': cohort}
    latest_date = latest['date']
    peer_day = peers[peers.date == latest_date]
    if peer_day.empty:
        peer_day = peers.sort_values('date').groupby('cell_id').tail(1)
        cohort += ' using each peer latest available date'
    metrics = ['bh_dl_prb_pct','bh_dl_traffic_gb','bh_active_users','bh_dl_throughput_mbps']
    labels = {'bh_dl_prb_pct':'DL PRB (%)','bh_dl_traffic_gb':'DL traffic (GB)','bh_active_users':'Active users','bh_dl_throughput_mbps':'DL user throughput (Mbps)'}
    rows=[]
    for col in metrics:
        if col not in peer_day: continue
        vals=pd.to_numeric(peer_day[col],errors='coerce').dropna()
        cell_val=pd.to_numeric(pd.Series([latest.get(col)]),errors='coerce').iloc[0]
        if len(vals) and pd.notna(cell_val):
            med=float(vals.median())
            rows.append({'KPI':labels[col],'Cell value':float(cell_val),'Peer median':med,'Difference':float(cell_val-med),'Peer cells':int(len(vals))})
    return {'available': bool(rows), 'cohort': cohort, 'peer_count': int(peer_day.cell_id.nunique()),
            'peer_date': str(pd.Timestamp(peer_day.date.max()).date()), 'comparison': pd.DataFrame(rows)}
