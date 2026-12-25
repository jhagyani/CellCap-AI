"""Evidence-led RAN congestion screening rules (hypotheses, not verified causes)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from cellcap.analytics.correlation import analyze_kpi_relationships

def _pct_change(current, baseline):
    if pd.isna(current) or pd.isna(baseline) or baseline <= 0:
        return float('nan')
    return float((current / baseline - 1) * 100)

def analyze_cell(g, forecast, threshold=80.0, peer_context=None):
    latest=g.iloc[-1]; prior=g.iloc[max(0,len(g)-8):-1]
    reasons=[]; actions=[]; evidence=[]; drivers=[]
    peak=float(forecast.predicted_bh_dl_prb_pct.max())
    days=int((forecast.predicted_bh_dl_prb_pct>=threshold).sum())
    if peak>=threshold:
        reasons.append('Forecast busy-hour DL PRB exceeds the configured screening threshold.')
        evidence.append(f'Forecast peak DL PRB: {peak:.1f}% vs threshold {threshold:.1f}%.')
        actions.append('Validate busy-hour PRB counters, scheduler utilization and available DL resources.')
        drivers.append({'driver':'Forecast resource pressure','strength':'Direct threshold signal','evidence':f'{peak:.1f}% forecast peak; {days} forecast days at/above threshold.'})
    if len(prior)>=3:
        base=float(prior.bh_dl_traffic_gb.mean()); current=float(latest.bh_dl_traffic_gb)
        growth=_pct_change(current,base)
        if pd.notna(growth) and growth>=10:
            reasons.append('Recent busy-hour DL traffic is elevated versus the preceding-week baseline.')
            evidence.append(f'Latest BH traffic {current:.2f} GB; preceding-week mean {base:.2f} GB ({growth:+.1f}%).')
            actions.append('Break down traffic growth by service, application, user segment and busy-hour distribution.')
            drivers.append({'driver':'Traffic growth','strength':'Elevated','evidence':f'{growth:+.1f}% versus preceding-week mean.'})
        users_base=float(prior.bh_active_users.mean()); users=float(latest.bh_active_users)
        ug=_pct_change(users,users_base)
        if pd.notna(ug) and ug>=10:
            reasons.append('Recent busy-hour active-user load is elevated.')
            evidence.append(f'Latest active users {users:.0f}; preceding-week mean {users_base:.0f} ({ug:+.1f}%).')
            actions.append('Review user distribution, mobility balance and hotspot concentration.')
            drivers.append({'driver':'Active-user growth','strength':'Elevated','evidence':f'{ug:+.1f}% versus preceding-week mean.'})
        tp=latest.get('bh_dl_throughput_mbps')
        tpbase=prior.bh_dl_throughput_mbps.mean() if 'bh_dl_throughput_mbps' in prior else float('nan')
        tp_change=_pct_change(tp,tpbase) if pd.notna(tp) and pd.notna(tpbase) else float('nan')
        if pd.notna(tp_change) and tp_change<=-10:
            reasons.append('Busy-hour DL user throughput is lower than the preceding-week baseline.')
            evidence.append(f'Latest throughput {tp:.2f} Mbps vs preceding-week mean {tpbase:.2f} Mbps ({tp_change:+.1f}%).')
            actions.append('Investigate radio quality, interference, scheduler behavior, MCS distribution and user location.')
            drivers.append({'driver':'Throughput degradation','strength':'Elevated','evidence':f'{tp_change:+.1f}% versus preceding-week mean.'})
    # Optional radio-quality / mobility KPIs are used only when present in the input.
    # Thresholds are screening heuristics and must be reviewed for vendor/counter definitions.
    optional_rules = [
        ('sinr_db', 'Low SINR', 'low', 5.0, 'Review interference, overshooting, antenna configuration and radio environment.'),
        ('cqi', 'Low CQI', 'low', 7.0, 'Review CQI distribution, radio conditions, MCS selection and user location.'),
        ('bler_pct', 'Elevated BLER', 'high', 15.0, 'Review link adaptation, channel quality, interference and retransmission behaviour.'),
        ('dl_retx_rate_pct', 'Elevated DL retransmission rate', 'high', 15.0, 'Review DL retransmission patterns, radio quality and scheduler/link-adaptation behaviour.'),
        ('ho_success_rate_pct', 'Low handover success', 'low', 95.0, 'Review handover preparation/execution failures, neighbor definitions and mobility parameters.'),
    ]
    for column, label, direction, limit, action in optional_rules:
        if column not in g.columns:
            continue
        series = pd.to_numeric(g[column], errors='coerce').dropna()
        if series.empty:
            continue
        value = float(series.iloc[-1])
        abnormal = value < limit if direction == 'low' else value > limit
        if abnormal:
            reasons.append(f'{label} signal is present in the latest available busy-hour record.')
            evidence.append(f'{label}: {value:.2f} (screening reference: {"below" if direction == "low" else "above"} {limit:.2f}).')
            actions.append(action)
            drivers.append({'driver': label, 'strength': 'Optional KPI screening signal',
                            'evidence': f'{value:.2f}; confirm counter definition, aggregation and vendor-specific threshold.'})

    rel=analyze_kpi_relationships(g)['pairs']
    prb_traffic=rel[(rel['KPI A']=='DL PRB (%)') & (rel['KPI B']=='DL traffic (GB)')]
    if not prb_traffic.empty and pd.notna(prb_traffic.iloc[0]['Pearson r']):
        corr=float(prb_traffic.iloc[0]['Pearson r'])
        evidence.append(f'Historical DL PRB / DL traffic Pearson correlation: r={corr:+.2f} across {int(prb_traffic.iloc[0]["Valid pairs"])} paired observations.')
        if corr>=.5:
            reasons.append('DL PRB and DL traffic have a strong positive historical linear association.')
            drivers.append({'driver':'PRB–traffic association','strength':'Strong positive association','evidence':f'Pearson r={corr:+.2f}; association does not establish causality.'})
    if peer_context and peer_context.get('available'):
        comp=peer_context['comparison']
        row=comp[comp.KPI=='DL PRB (%)']
        if not row.empty:
            diff=float(row.iloc[0]['Difference'])
            evidence.append(f'Latest DL PRB is {diff:+.1f} percentage points versus {peer_context["cohort"]} median ({peer_context["peer_count"]} peer cells).')
            if diff>=10:
                reasons.append('Cell DL PRB is materially above its available peer-cohort median.')
                actions.append('Review cell-specific load distribution and validate whether traffic can be balanced to suitable cells; confirm RF adjacency before mobility changes.')
                drivers.append({'driver':'Peer-relative PRB elevation','strength':'Elevated','evidence':f'{diff:+.1f} pp versus peer median.'})
    if days>=3:
        reasons.append(f'Forecast indicates {days} days at or above the configured threshold.')
        actions.append('Prioritize this cell for capacity review and monitor the next busy-hour trend.')
    if not reasons:
        reasons=['No strong congestion signal identified by the available rule set.']
        evidence.append('Available indicators do not cross configured screening rules.')
        actions.append('Continue routine monitoring; validate with additional radio-quality, mobility, interference and neighbor-cell KPIs.')
    risk='High' if peak>=threshold else ('Watch' if peak>=threshold-10 else 'Low')
    # Prioritization score is a transparent heuristic, not a probability of congestion.
    score = min(40.0, max(0.0, (peak / max(float(threshold), 1.0)) * 30.0))
    score += min(20.0, days * (20.0 / max(len(forecast), 1)))
    score += min(25.0, len(drivers) * 5.0)
    if peer_context and peer_context.get('available'):
        peer_prb = peer_context['comparison']
        peer_row = peer_prb[peer_prb.KPI == 'DL PRB (%)']
        if not peer_row.empty and float(peer_row.iloc[0]['Difference']) >= 10:
            score += 10.0
    score = int(round(min(100.0, score)))
    priority = 'P1 – Immediate review' if score >= 75 else ('P2 – Planned investigation' if score >= 50 else ('P3 – Monitor' if score >= 30 else 'Routine monitoring'))
    return {'risk':risk,'peak_prb':peak,'days_over_threshold':days,'optimization_priority_score':score,
            'optimization_priority':priority,'reasons':list(dict.fromkeys(reasons)),
            'evidence':list(dict.fromkeys(evidence)),'actions':list(dict.fromkeys(actions)),
            'drivers':drivers,'relationships':rel,
            'caveat':'Evidence-led screening hypotheses only. Correlation and peer comparison do not establish causality. Same-site or same-technology cohorts are not verified RF neighbors. Confirm with RF quality, interference, mobility, scheduler, antenna and actual neighbor-relation data before network changes.'}
