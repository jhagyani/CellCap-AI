# Stage 2 — Neighbor Load-Imbalance Screening

## Purpose
Screen validated directional neighbor relations for aligned hourly periods in which a source cell is congested while its listed neighbor is materially less loaded.

## Screening logic
A directional pair is reported for an hour only when all three conditions are true:
1. Source DL PRB is greater than or equal to the configured source threshold.
2. Neighbor DL PRB is less than or equal to the configured neighbor ceiling.
3. Source minus neighbor DL PRB is greater than or equal to the configured minimum gap (percentage points).

The two observations must have the same date and hour. Only active directional relations in the uploaded inventory are considered.

## Interpretation and limitations
- Candidate hours are screening evidence, not proof that traffic can be shifted.
- Inventory neighbor relations are candidate topology evidence, not proof of RF coverage overlap.
- Before an engineering recommendation, validate coverage overlap, handover attempts/success, band and RAT compatibility, neighbor configuration, target-cell headroom and vendor-specific mobility/load-balancing behavior.
- The module does not perform traffic steering, modify network configuration or estimate actual transferred traffic.
- KPI-only analysis and all existing CellCap AI modules remain usable without inventory upload.

## Default thresholds
- Source DL PRB: 80%
- Neighbor DL PRB ceiling: 50%
- Minimum DL PRB gap: 20 percentage points

Thresholds are user-adjustable in Cluster Analysis.
