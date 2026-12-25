"""Geospatial RAN inventory enrichment and sector geometry helpers."""
from __future__ import annotations
import math
import pandas as pd

def build_geospatial_inventory(inventory, priority_detail=None):
    if not inventory or not inventory.get("available"):
        return {"available": False, "reason": "Upload and validate the site/cell inventory first."}
    cells = inventory["cells"].copy()
    sites = inventory["sites"].copy()
    neighbors = inventory["neighbors"].copy()
    for col in ("Latitude", "Longitude", "Azimuth_deg"):
        if col in cells: cells[col] = pd.to_numeric(cells[col], errors="coerce")
    for col in ("Latitude", "Longitude"):
        sites[col] = pd.to_numeric(sites[col], errors="coerce")
    cells = cells.dropna(subset=["Latitude", "Longitude"]).copy()
    sites = sites.dropna(subset=["Latitude", "Longitude"]).copy()
    if cells.empty: return {"available": False, "reason": "No cells have valid coordinates."}
    if priority_detail is not None and not priority_detail.empty:
        p = priority_detail.copy()
        id_col = "Cell ID" if "Cell ID" in p else "cell_id" if "cell_id" in p else None
        if id_col:
            cells = cells.merge(p, left_on="Cell_ID", right_on=id_col, how="left", suffixes=("", "_priority"))
    cells["Azimuth_deg"] = cells.get("Azimuth_deg", pd.Series(index=cells.index, dtype=float))
    cells["Azimuth_deg"] = pd.to_numeric(cells["Azimuth_deg"], errors="coerce")
    cells["Azimuth_available"] = cells["Azimuth_deg"].between(0, 359.999)
    cells["Operational"] = cells["Operational_Status"].astype(str).str.lower().isin(["on air", "active", "in service"])
    return {"available": True, "cells": cells, "sites": sites, "neighbors": neighbors,
            "summary": {"cells_mapped": int(len(cells)), "sites_mapped": int(len(sites)),
                        "cells_with_azimuth": int(cells["Azimuth_available"].sum()),
                        "active_relations": int(neighbors["Relation_Active"].astype(str).str.lower().isin(["yes", "true", "active", "1", "y"]).sum())}}

def destination(lat, lon, bearing_deg, distance_km=0.8):
    """Great-circle destination point, used only to draw illustrative sector bearings."""
    r=6371.0088; br=math.radians(float(bearing_deg)); p1=math.radians(float(lat)); l1=math.radians(float(lon)); d=distance_km/r
    p2=math.asin(math.sin(p1)*math.cos(d)+math.cos(p1)*math.sin(d)*math.cos(br))
    l2=l1+math.atan2(math.sin(br)*math.sin(d)*math.cos(p1), math.cos(d)-math.sin(p1)*math.sin(p2))
    return math.degrees(p2), ((math.degrees(l2)+540)%360)-180


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance between WGS84 coordinate pairs, in kilometres."""
    r=6371.0088
    p1,p2=math.radians(float(lat1)),math.radians(float(lat2))
    dp=math.radians(float(lat2)-float(lat1)); dl=math.radians(float(lon2)-float(lon1))
    a=math.sin(dp/2)**2+math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2*r*math.asin(min(1.0,math.sqrt(a)))

def circular_angle_difference(a, b):
    """Smallest absolute angular difference in degrees; None if either bearing is absent."""
    try:
        if pd.isna(a) or pd.isna(b): return None
        return abs((float(a)-float(b)+180.0)%360.0-180.0)
    except (TypeError, ValueError):
        return None


def identify_spatial_congestion_clusters(cells, radius_km=1.5, prb_threshold_pct=80.0):
    """Group forecast-congested cells connected within a geographic radius.

    This is a proximity screen, not a propagation/coverage-overlap model.
    """
    required = {"Cell_ID", "Latitude", "Longitude", "Forecast peak PRB (%)"}
    if not required.issubset(cells.columns):
        return {"available": False, "reason": "Forecast PRB and cell coordinates are required for spatial congestion clustering."}
    if not 0.1 <= float(radius_km) <= 20 or not 1 <= float(prb_threshold_pct) <= 100:
        return {"available": False, "reason": "Radius or PRB threshold is outside the supported range."}
    d = cells.copy()
    for col in ["Latitude", "Longitude", "Forecast peak PRB (%)"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["Latitude", "Longitude", "Forecast peak PRB (%)"]).copy()
    d = d[d["Forecast peak PRB (%)"] >= float(prb_threshold_pct)].drop_duplicates("Cell_ID").reset_index(drop=True)
    if d.empty:
        return {"available": True, "clusters": pd.DataFrame(), "members": d, "summary": {"clusters": 0, "cells_in_clusters": 0}, "reason": "No cells exceed the selected forecast congestion threshold."}
    parent = list(range(len(d)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a,b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[rb] = ra
    for i in range(len(d)):
        for j in range(i+1, len(d)):
            dist = haversine_km(d.loc[i,"Latitude"], d.loc[i,"Longitude"], d.loc[j,"Latitude"], d.loc[j,"Longitude"])
            if dist <= float(radius_km): union(i,j)
    groups = {}
    for i in range(len(d)): groups.setdefault(find(i), []).append(i)
    rows=[]; member_rows=[]
    for n, indices in enumerate(groups.values(), start=1):
        g=d.loc[indices].copy(); cluster_id=f"GEO-{n:02d}"
        g["Spatial cluster"] = cluster_id; member_rows.append(g)
        rows.append({"Spatial cluster":cluster_id,"Cells":len(g),"Cell IDs":", ".join(g["Cell_ID"].astype(str)),
                     "Centroid latitude":g["Latitude"].mean(),"Centroid longitude":g["Longitude"].mean(),
                     "Mean forecast PRB (%)":g["Forecast peak PRB (%)"].mean(),
                     "Maximum forecast PRB (%)":g["Forecast peak PRB (%)"].max()})
    clusters=pd.DataFrame(rows).sort_values(["Maximum forecast PRB (%)","Cells"],ascending=False).reset_index(drop=True)
    members=pd.concat(member_rows,ignore_index=True)
    return {"available":True,"clusters":clusters,"members":members,
            "summary":{"clusters":int(len(clusters)),"cells_in_clusters":int(len(members))}}
