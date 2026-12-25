from __future__ import annotations
import pandas as pd
from cellcap.analytics.geospatial import haversine_km
from cellcap.forecasting.predictive import evaluate_predictive_horizon


def _spatial_groups(cells: pd.DataFrame, radius_km: float) -> dict:
    required={"Cell_ID","Latitude","Longitude"}
    if not required.issubset(cells.columns):
        return {}
    d=cells.dropna(subset=["Cell_ID","Latitude","Longitude"]).drop_duplicates("Cell_ID").reset_index(drop=True)
    parent=list(range(len(d)))
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(a,b):
        ra,rb=find(a),find(b)
        if ra!=rb: parent[rb]=ra
    for i in range(len(d)):
        for j in range(i+1,len(d)):
            if haversine_km(d.loc[i,"Latitude"],d.loc[i,"Longitude"],d.loc[j,"Latitude"],d.loc[j,"Longitude"]) <= radius_km:
                union(i,j)
    roots={}; result={}
    for i,row in d.iterrows():
        root=find(i)
        if root not in roots: roots[root]=f"GEO-{len(roots)+1:02d}"
        result[str(row.Cell_ID)]=roots[root]
    return result


def build_predictive_site_cluster_risk(forecasts: dict, cell_ids: list[str], inventory: dict,
                                       horizon: int=7, threshold: float=80.0,
                                       radius_km: float=1.5) -> dict:
    """Aggregate cell forecasts by inventory site and coordinate-proximity groups."""
    if horizon not in (7,14,28):
        return {"available":False,"reason":"Forecast horizon must be 7, 14 or 28 days."}
    if not 0.1 <= float(radius_km) <= 20:
        return {"available":False,"reason":"Spatial radius must be between 0.1 and 20 km."}
    if not inventory or not inventory.get("available"):
        return {"available":False,"reason":"Upload and validate the Site & Cell Inventory workbook first."}
    cells=inventory["cells"].copy()
    required={"Cell_ID","Site_ID","Latitude","Longitude"}
    if not required.issubset(cells.columns):
        return {"available":False,"reason":"Inventory is missing cell/site identity or coordinates."}
    cells["Cell_ID"]=cells.Cell_ID.astype(str)
    cells["Site_ID"]=cells.Site_ID.astype(str)
    cells["Spatial group"] = cells.Cell_ID.map(_spatial_groups(cells,radius_km))
    metadata=cells[["Cell_ID","Site_ID","Spatial group","Latitude","Longitude"]].drop_duplicates("Cell_ID")
    frames=[]; excluded=[]
    for cid in map(str,cell_ids):
        try:
            history=forecasts[cid][0].copy(); history.attrs["screening_threshold"]=float(threshold)
            result=evaluate_predictive_horizon(history,int(horizon))
            if not result.get("available"):
                excluded.append({"Cell ID":cid,"Reason":result.get("reason","Insufficient history")}); continue
            fc=result["forecast"][["date","predicted_bh_dl_prb_pct"]].copy()
            fc["Cell_ID"]=cid; fc["At risk"] = fc.predicted_bh_dl_prb_pct >= float(threshold)
            frames.append(fc)
        except Exception as exc:
            excluded.append({"Cell ID":cid,"Reason":f"Forecast evaluation failed: {exc}"})
    if not frames:
        return {"available":False,"reason":"No selected cells have sufficient history for this horizon.","excluded":pd.DataFrame(excluded)}
    daily_cells=pd.concat(frames,ignore_index=True).merge(metadata,on="Cell_ID",how="left")
    missing=daily_cells[daily_cells.Site_ID.isna()]["Cell_ID"].drop_duplicates().tolist()
    daily_cells=daily_cells.dropna(subset=["Site_ID"])
    if daily_cells.empty:
        return {"available":False,"reason":"No forecast cells could be matched to validated site inventory.","excluded":pd.DataFrame(excluded)}
    def aggregate(group_cols, label_col):
        g=daily_cells.groupby(group_cols,dropna=False).agg(
            **{"Cells forecast":("Cell_ID","nunique"),"Cells at risk":("At risk","sum"),
               "Mean forecast PRB (%)":("predicted_bh_dl_prb_pct","mean"),
               "Maximum forecast PRB (%)":("predicted_bh_dl_prb_pct","max")}).reset_index()
        g["At-risk cell share (%)"]=100*g["Cells at risk"]/g["Cells forecast"].clip(lower=1)
        return g
    site_daily=aggregate(["Site_ID","date"],"Site_ID")
    cluster_daily=aggregate(["Spatial group","date"],"Spatial group")
    site_summary=site_daily.groupby("Site_ID",as_index=False).agg(
        **{"Cells forecast":("Cells forecast","max"),"Peak at-risk cells":("Cells at risk","max"),
           "Peak at-risk share (%)":("At-risk cell share (%)","max"),
           "Maximum forecast PRB (%)":("Maximum forecast PRB (%)","max"),
           "Mean forecast PRB (%)":("Mean forecast PRB (%)","mean")})
    cluster_summary=cluster_daily.groupby("Spatial group",as_index=False).agg(
        **{"Cells forecast":("Cells forecast","max"),"Peak at-risk cells":("Cells at risk","max"),
           "Peak at-risk share (%)":("At-risk cell share (%)","max"),
           "Maximum forecast PRB (%)":("Maximum forecast PRB (%)","max"),
           "Mean forecast PRB (%)":("Mean forecast PRB (%)","mean")})
    site_summary=site_summary.sort_values(["Peak at-risk share (%)","Maximum forecast PRB (%)"],ascending=False)
    cluster_summary=cluster_summary.sort_values(["Peak at-risk share (%)","Maximum forecast PRB (%)"],ascending=False)
    summary={"sites_assessed":int(site_summary.Site_ID.nunique()),"spatial_groups_assessed":int(cluster_summary["Spatial group"].nunique()),
             "cells_forecast":int(daily_cells.Cell_ID.nunique()),"cells_without_site_match":int(len(missing)),
             "cells_excluded":int(len(excluded)),"horizon_days":int(horizon),"threshold_pct":float(threshold),"radius_km":float(radius_km)}
    return {"available":True,"summary":summary,"site_summary":site_summary,"cluster_summary":cluster_summary,
            "site_daily":site_daily,"cluster_daily":cluster_daily,"excluded":pd.DataFrame(excluded),
            "unmatched_cells":missing,"cell_forecasts":daily_cells}
