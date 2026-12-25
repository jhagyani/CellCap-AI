import pandas as pd
from cellcap.analytics.priority_ranking import rank_capacity_priorities

def test_priority_ranking_orders_high_gap_cell_first():
    df = pd.DataFrame([
        {"Cell ID":"A", "Forecast peak PRB (%)":70, "Capacity uplift required (%)":0},
        {"Cell ID":"B", "Forecast peak PRB (%)":100, "Capacity uplift required (%)":25},
    ])
    r = rank_capacity_priorities(df)
    assert r["available"]
    assert r["detail"].iloc[0]["Cell ID"] == "B"
    assert r["summary"]["cells_ranked"] == 2

def test_optional_hotspot_and_imbalance_evidence_raise_source_score():
    df = pd.DataFrame([
        {"Cell ID":"A", "Forecast peak PRB (%)":85, "Capacity uplift required (%)":6.25},
        {"Cell ID":"B", "Forecast peak PRB (%)":85, "Capacity uplift required (%)":6.25},
    ])
    hs = {"available":True, "cell_summary":pd.DataFrame([{"Cell_ID":"A", "Hotspot_Windows":4}])}
    im = {"available":True, "events":pd.DataFrame([{"Source_Cell_ID":"A"},{"Source_Cell_ID":"A"}])}
    r = rank_capacity_priorities(df, hs, im)
    out = r["detail"].set_index("Cell ID")
    assert out.loc["A", "Engineering priority score"] > out.loc["B", "Engineering priority score"]

def test_invalid_input_returns_unavailable():
    r = rank_capacity_priorities(pd.DataFrame([{"Cell ID":"A"}]))
    assert not r["available"]
