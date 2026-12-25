import pandas as pd

def derive_busy_hour(hourly: pd.DataFrame, daily: pd.DataFrame, definition='Maximum DL traffic'):
    key = 'dl_traffic_gb' if definition == 'Maximum DL traffic' else 'dl_prb_pct'
    bh = (hourly.sort_values(['cell_id','date',key,'hour'], ascending=[True,True,False,True])
          .drop_duplicates(['cell_id','date']).sort_values(['cell_id','date']).copy())
    bh = bh.rename(columns={'dl_prb_pct':'bh_dl_prb_pct','ul_prb_pct':'bh_ul_prb_pct',
        'active_users':'bh_active_users','dl_traffic_gb':'bh_dl_traffic_gb',
        'dl_user_throughput_mbps':'bh_dl_throughput_mbps','hour':'busy_hour'})
    if 'technology' in daily.columns:
        tech = daily[['cell_id','technology']].dropna(subset=['cell_id']).drop_duplicates('cell_id')
        bh = bh.merge(tech,on='cell_id',how='left')
    else: bh['technology'] = 'Unknown'
    if 'site_id' in daily.columns:
        sites = daily[['cell_id','site_id']].drop_duplicates('cell_id')
        bh = bh.merge(sites,on='cell_id',how='left')
    if 'cluster_id' in daily.columns:
        clusters = daily[['cell_id','cluster_id']].drop_duplicates('cell_id')
        bh = bh.merge(clusters,on='cell_id',how='left')
    if 'latitude' in daily.columns and 'longitude' in daily.columns:
        geo = daily[['cell_id','latitude','longitude']].drop_duplicates('cell_id')
        bh = bh.merge(geo,on='cell_id',how='left')
    bh['technology'] = bh.technology.fillna('Unknown')
    return bh
