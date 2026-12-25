import pandas as pd
from cellcap.analytics.load_imbalance import detect_neighbor_load_imbalance


def test_detects_aligned_busy_source_and_lower_load_neighbor():
    hourly = pd.DataFrame([
        {"date": pd.Timestamp("2026-01-01"), "hour": 10, "cell_id": "A", "dl_prb_pct": 91},
        {"date": pd.Timestamp("2026-01-01"), "hour": 10, "cell_id": "B", "dl_prb_pct": 32},
        {"date": pd.Timestamp("2026-01-01"), "hour": 11, "cell_id": "A", "dl_prb_pct": 86},
        {"date": pd.Timestamp("2026-01-01"), "hour": 11, "cell_id": "B", "dl_prb_pct": 45},
    ])
    inventory = {"available": True, "neighbors": pd.DataFrame([
        {"Source_Cell_ID": "A", "Neighbor_Cell_ID": "B", "Relation_Active": True}
    ])}
    result = detect_neighbor_load_imbalance(hourly, inventory, 80, 50, 20)
    assert result["available"] is True
    assert result["summary"]["candidate_hours"] == 2
    assert result["summary"]["directional_pairs"] == 1


def test_does_not_flag_inactive_neighbor_relation():
    hourly = pd.DataFrame([
        {"date": pd.Timestamp("2026-01-01"), "hour": 10, "cell_id": "A", "dl_prb_pct": 95},
        {"date": pd.Timestamp("2026-01-01"), "hour": 10, "cell_id": "B", "dl_prb_pct": 20},
    ])
    inventory = {"available": True, "neighbors": pd.DataFrame([
        {"Source_Cell_ID": "A", "Neighbor_Cell_ID": "B", "Relation_Active": False}
    ])}
    result = detect_neighbor_load_imbalance(hourly, inventory)
    assert result["available"] is False


def test_requires_same_date_and_hour():
    hourly = pd.DataFrame([
        {"date": pd.Timestamp("2026-01-01"), "hour": 10, "cell_id": "A", "dl_prb_pct": 95},
        {"date": pd.Timestamp("2026-01-01"), "hour": 11, "cell_id": "B", "dl_prb_pct": 20},
    ])
    inventory = {"available": True, "neighbors": pd.DataFrame([
        {"Source_Cell_ID": "A", "Neighbor_Cell_ID": "B", "Relation_Active": True}
    ])}
    result = detect_neighbor_load_imbalance(hourly, inventory)
    assert result["available"] is True
    assert result["summary"]["candidate_hours"] == 0
