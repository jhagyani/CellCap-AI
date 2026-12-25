import pandas as pd
from cellcap.analytics.geospatial import identify_spatial_congestion_clusters

def test_nearby_congested_cells_cluster_together():
    d=pd.DataFrame({"Cell_ID":["A","B","C"],"Latitude":[13.0,13.001,13.1],"Longitude":[80.0,80.001,80.1],"Forecast peak PRB (%)":[90,85,92]})
    r=identify_spatial_congestion_clusters(d, radius_km=1.0, prb_threshold_pct=80)
    assert r["available"] and len(r["clusters"]) == 2
    assert r["summary"]["cells_in_clusters"] == 3

def test_below_threshold_cells_excluded():
    d=pd.DataFrame({"Cell_ID":["A","B"],"Latitude":[13,13.001],"Longitude":[80,80.001],"Forecast peak PRB (%)":[79,60]})
    r=identify_spatial_congestion_clusters(d, 1.0, 80)
    assert r["available"] and r["clusters"].empty

def test_invalid_radius_rejected():
    d=pd.DataFrame({"Cell_ID":["A"],"Latitude":[13],"Longitude":[80],"Forecast peak PRB (%)":[90]})
    assert not identify_spatial_congestion_clusters(d, 0, 80)["available"]
