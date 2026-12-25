import pandas as pd
from cellcap.analytics.geospatial import destination, build_geospatial_inventory

def test_destination_due_north_moves_latitude():
    lat, lon = destination(0, 0, 0, 1)
    assert lat > 0 and abs(lon) < 0.001

def test_destination_due_east_moves_longitude():
    lat, lon = destination(0, 0, 90, 1)
    assert lon > 0 and abs(lat) < 0.001

def test_missing_inventory_is_unavailable():
    assert not build_geospatial_inventory(None)["available"]

def test_valid_inventory_summary():
    inv={"available":True,"cells":pd.DataFrame([{"Cell_ID":"A","Latitude":1,"Longitude":2,"Azimuth_deg":90,"Operational_Status":"On Air"}]),"sites":pd.DataFrame([{"Site_ID":"S","Latitude":1,"Longitude":2}]),"neighbors":pd.DataFrame([{"Source_Cell_ID":"A","Neighbor_Cell_ID":"B","Relation_Active":"Yes"}])}
    r=build_geospatial_inventory(inv)
    assert r["available"] and r["summary"]["cells_with_azimuth"] == 1


def test_haversine_zero_distance():
    from cellcap.analytics.geospatial import haversine_km
    assert haversine_km(12.0, 80.0, 12.0, 80.0) == 0

def test_haversine_one_degree_equator():
    from cellcap.analytics.geospatial import haversine_km
    assert 111.0 < haversine_km(0, 0, 0, 1) < 112.0

def test_circular_azimuth_difference_wraparound():
    from cellcap.analytics.geospatial import circular_angle_difference
    assert circular_angle_difference(350, 10) == 20

def test_missing_azimuth_difference():
    from cellcap.analytics.geospatial import circular_angle_difference
    assert circular_angle_difference(None, 90) is None
