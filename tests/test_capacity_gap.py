import pandas as pd
from cellcap.analytics.capacity_gap import estimate_capacity_gap


def test_capacity_uplift_is_zero_below_target_and_positive_above():
    df = pd.DataFrame([
        {"Cell ID": "A", "Forecast peak PRB (%)": 70, "Latest BH traffic (GB)": 100},
        {"Cell ID": "B", "Forecast peak PRB (%)": 100, "Latest BH traffic (GB)": 100},
    ])
    r = estimate_capacity_gap(df, 80)
    assert r["available"]
    out = r["detail"].set_index("Cell ID")
    assert out.loc["A", "Capacity uplift required (%)"] == 0
    assert out.loc["B", "Capacity uplift required (%)"] == 25
    assert out.loc["B", "Estimated additional BH traffic headroom (GB)"] == 25


def test_inventory_site_metadata_is_attached():
    df = pd.DataFrame([{"Cell ID": "A", "Forecast peak PRB (%)": 90, "Latest BH traffic (GB)": 50}])
    inv = {"available": True, "cells": pd.DataFrame([{"Cell_ID": "A", "Site_ID": "S1", "Technology": "LTE", "Band": "1800"}])}
    r = estimate_capacity_gap(df, 80, inv)
    assert r["detail"].iloc[0]["Site ID"] == "S1"
    assert r["detail"].iloc[0]["Technology"] == "LTE"


def test_invalid_target_is_rejected():
    df = pd.DataFrame([{"Cell ID": "A", "Forecast peak PRB (%)": 90, "Latest BH traffic (GB)": 50}])
    assert not estimate_capacity_gap(df, 0)["available"]
