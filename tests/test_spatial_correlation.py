import pandas as pd
from cellcap.analytics.spatial_correlation import analyze_neighbor_spatial_correlation

def sample():
    cells = pd.DataFrame({
        'Cell_ID':['A','B','C'], 'Latitude':[13.0,13.001,13.02],
        'Longitude':[80.0,80.001,80.02], 'Forecast peak PRB (%)':[90,45,88]})
    neighbors = pd.DataFrame({
        'Source_Cell_ID':['A','C','B'], 'Neighbor_Cell_ID':['B','A','C'],
        'Relation_Active':['Yes','Yes','No']})
    return cells, neighbors

def test_active_directional_pairs_are_analyzed():
    c,n=sample(); r=analyze_neighbor_spatial_correlation(c,n)
    assert r['available'] and r['summary']['active_pairs']==2
    assert r['summary']['source_high_neighbor_lower']==1

def test_inactive_relations_are_excluded():
    c,n=sample(); n['Relation_Active']='No'
    r=analyze_neighbor_spatial_correlation(c,n)
    assert r['available'] and r['summary']['active_pairs']==0

def test_missing_forecast_or_coordinates_returns_unavailable():
    c,n=sample(); c=c.drop(columns=['Forecast peak PRB (%)'])
    assert not analyze_neighbor_spatial_correlation(c,n)['available']
