# CellCap AI — Architecture Overview

## Application layers

1. **Presentation:** Streamlit dashboard, interactive filters, tables, charts and export controls.
2. **Input and validation:** KPI workbook loader, busy-hour derivation, data-quality checks and separate site/cell inventory validation.
3. **Analytics:** cell/network congestion, cluster/hotspot screening, peer context, capacity gap, priority ranking and geospatial analysis.
4. **Predictive intelligence:** per-cell forecasting, network/site/cluster aggregation, early warnings and evidence-linked recommendations.
5. **Decision support:** action planning, first-order intervention sensitivity and engineering action/KPI outcome tracking.
6. **Reporting:** CSV and supported report exports.

## Data flow

```text
KPI workbook ──> validation ──> busy-hour derivation ──> cell/network analytics
                                                        │
                                                        ├──> forecasting and risk
                                                        ├──> RCA and recommendations
                                                        └──> capacity scenarios

Bundled or uploaded inventory ──> inventory validation ──> site/cell/neighbor context
                                                        │
                                                        └──> geospatial and site-aware analysis

Recommendations + forecasts ──> action planner ──> intervention sensitivity
                                             └──> action tracker ──> pre/post KPI assessment
```

## Default inventory behaviour

At startup, `app.py` checks for `data/CellCap_AI_Demo_Site_Cell_Inventory.xlsx`. If present, it reads the workbook bytes and uses them as the default inventory input. A workbook selected through the sidebar uploader takes precedence. The KPI workbook remains a separate input and can be replaced independently.

## Key engineering boundaries

- KPI and inventory are separate inputs joined using `Cell_ID`.
- Site membership and geographic proximity are not equivalent to RF neighbor eligibility.
- Forecasting and scenario outputs are decision-support estimates, not guaranteed outcomes.
- The app does not execute OSS or network configuration actions.
- Action tracker CSV import/export is the persistence mechanism in this release.
