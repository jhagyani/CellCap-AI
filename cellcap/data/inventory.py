"""Site/cell inventory parsing and non-destructive validation for CellCap AI."""
from __future__ import annotations
import io
import numpy as np
import pandas as pd

REQUIRED_SHEETS = {"Cell_Inventory", "Neighbor_Relations", "Site_Inventory"}
CELL_REQUIRED = {"Cell_ID", "Site_ID", "Technology", "Band", "Latitude", "Longitude", "Operational_Status"}
SITE_REQUIRED = {"Site_ID", "Latitude", "Longitude", "Operational_Status"}
NEIGHBOR_REQUIRED = {"Source_Cell_ID", "Neighbor_Cell_ID", "Relation_Type", "Relation_Active"}

class InventoryValidationError(ValueError):
    pass

def _missing_columns(df, required):
    return sorted(required - set(df.columns))

def load_inventory(file_obj, expected_cell_ids=None):
    """Load workbook sheets and return normalized frames plus validation findings."""
    try:
        raw = file_obj if isinstance(file_obj, (bytes, bytearray)) else file_obj.read()
        book = pd.ExcelFile(io.BytesIO(raw))
    except Exception as exc:
        raise InventoryValidationError(f"Unable to read inventory workbook: {exc}") from exc
    missing_sheets = sorted(REQUIRED_SHEETS - set(book.sheet_names))
    if missing_sheets:
        raise InventoryValidationError("Missing required worksheet(s): " + ", ".join(missing_sheets))
    cells = pd.read_excel(book, "Cell_Inventory")
    sites = pd.read_excel(book, "Site_Inventory")
    neighbors = pd.read_excel(book, "Neighbor_Relations")
    for frame in (cells, sites, neighbors):
        frame.columns = [str(c).strip() for c in frame.columns]
    for frame, col in ((cells, "Cell_ID"), (cells, "Site_ID"), (sites, "Site_ID"),
                       (neighbors, "Source_Cell_ID"), (neighbors, "Neighbor_Cell_ID")):
        if col in frame:
            frame[col] = frame[col].astype("string").str.strip()
    errors, warnings = [], []
    for name, frame, required in (("Cell_Inventory", cells, CELL_REQUIRED),
                                  ("Site_Inventory", sites, SITE_REQUIRED),
                                  ("Neighbor_Relations", neighbors, NEIGHBOR_REQUIRED)):
        absent = _missing_columns(frame, required)
        if absent: errors.append(f"{name}: missing columns {', '.join(absent)}")
    if errors:
        return {"available": False, "errors": errors, "warnings": warnings,
                "cells": cells, "sites": sites, "neighbors": neighbors,
                "summary": {"cells": len(cells), "sites": len(sites), "neighbors": len(neighbors)}}
    if cells.Cell_ID.isna().any() or (cells.Cell_ID == "").any(): errors.append("Cell_Inventory contains blank Cell_ID values.")
    if cells.Cell_ID.duplicated().any(): errors.append("Duplicate Cell_ID values: " + ", ".join(cells.loc[cells.Cell_ID.duplicated(False), "Cell_ID"].astype(str).unique()))
    if sites.Site_ID.isna().any() or (sites.Site_ID == "").any(): errors.append("Site_Inventory contains blank Site_ID values.")
    if sites.Site_ID.duplicated().any(): errors.append("Duplicate Site_ID values detected.")
    cell_ids, site_ids = set(cells.Cell_ID.dropna()), set(sites.Site_ID.dropna())
    missing_site = sorted(set(cells.Site_ID.dropna()) - site_ids)
    if missing_site: errors.append("Cells reference unknown Site_ID(s): " + ", ".join(missing_site))
    orphan_sites = sorted(site_ids - set(cells.Site_ID.dropna()))
    if orphan_sites: warnings.append("Sites without cells: " + ", ".join(orphan_sites))
    for label, frame in (("Cell", cells), ("Site", sites)):
        lat = pd.to_numeric(frame.Latitude, errors="coerce"); lon = pd.to_numeric(frame.Longitude, errors="coerce")
        bad = lat.isna() | lon.isna() | ~lat.between(-90, 90) | ~lon.between(-180, 180)
        if bad.any(): errors.append(f"{label} inventory has {int(bad.sum())} invalid/missing coordinate row(s).")
    expected = set(map(str, expected_cell_ids or []))
    actual = set(cells.Cell_ID.dropna().astype(str))
    missing_kpi = sorted(expected - actual); extra_inventory = sorted(actual - expected) if expected else []
    if missing_kpi: errors.append("KPI cells missing from inventory: " + ", ".join(missing_kpi))
    if extra_inventory: warnings.append("Inventory cells not present in current KPI workbook: " + ", ".join(extra_inventory))
    bad_refs = (~neighbors.Source_Cell_ID.isin(cell_ids)) | (~neighbors.Neighbor_Cell_ID.isin(cell_ids))
    if bad_refs.any(): errors.append(f"Neighbor_Relations contains {int(bad_refs.sum())} row(s) with unknown cell references.")
    self_links = neighbors.Source_Cell_ID == neighbors.Neighbor_Cell_ID
    if self_links.any(): errors.append(f"Neighbor_Relations contains {int(self_links.sum())} self-link(s).")
    dup_pairs = neighbors.duplicated(["Source_Cell_ID", "Neighbor_Cell_ID"], keep=False)
    if dup_pairs.any(): warnings.append(f"{int(dup_pairs.sum())} rows belong to duplicate directional neighbor pairs.")
    if "Relation_Active" in neighbors and neighbors.Relation_Active.isna().any(): warnings.append("Some neighbor relation active-status values are blank.")
    if "Operational_Status" in cells:
        inactive = ~cells.Operational_Status.astype(str).str.strip().str.lower().isin(["on air", "active", "in service"])
        if inactive.any(): warnings.append(f"{int(inactive.sum())} cell(s) are not marked On Air/Active/In Service.")
    cells["Latitude"] = pd.to_numeric(cells.Latitude, errors="coerce")
    cells["Longitude"] = pd.to_numeric(cells.Longitude, errors="coerce")
    return {"available": not errors, "errors": errors, "warnings": warnings,
            "cells": cells, "sites": sites, "neighbors": neighbors,
            "summary": {"cells": len(cells), "sites": len(sites), "neighbors": len(neighbors),
                        "kpi_cells_matched": len(expected & actual), "missing_kpi_cells": len(missing_kpi),
                        "inventory_only_cells": len(extra_inventory)}}
