# Stage 4 – Intelligent Engineering Capacity Priority Ranking

The ranking combines four bounded 0–100 evidence components:

| Component | Weight | Meaning |
|---|---:|---|
| Forecast congestion severity | 30% | Forecast peak DL PRB, bounded to 0–100 |
| Capacity gap | 35% | Required effective uplift, scaled to 50% uplift = 100 |
| Hotspot persistence | 20% | Cell recurrence relative to the highest recurrence in the selected cluster |
| Neighbor imbalance | 15% | Source-cell candidate hours relative to the highest count in the selected cluster |

Tiers: P1 ≥75; P2 ≥50 and <75; P3 <50. Missing optional evidence contributes zero. Scores are relative screening indicators within the selected cluster, not vendor-certified engineering decisions. Validate data coverage, RF overlap, mobility, spectrum, bandwidth, MIMO, scheduler and target-cell headroom before action.
