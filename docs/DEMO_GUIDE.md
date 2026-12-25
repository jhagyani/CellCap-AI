# CellCap AI — 4-minute demonstration guide

## Preparation

1. Launch the application using `python -m streamlit run app.py --server.port 8502`.
2. Load the bundled `CellCap_BH_Sample.xlsx` KPI workbook using the sidebar uploader if it is not already selected.
3. Confirm the bundled inventory is active in **Site & Cell Inventory**. It should validate 8 cells, 4 sites and 14 directional neighbor relations.

## Suggested walkthrough

**0:00–0:30 — Introduction**  
Explain the engineering problem: identify busy-hour congestion, understand its context, forecast risk and organize engineering follow-up.

**0:30–1:15 — Network and cell intelligence**  
Show the overview, congestion heatmap and a selected cell's KPI profile.

**1:15–2:00 — Geospatial and cluster intelligence**  
Show site/cell inventory validation, sector azimuth visualization, neighbor references and simultaneous hotspot analysis. Clarify that neighbor links are candidate evidence, not proof of traffic-transfer feasibility.

**2:00–2:45 — Predictive intelligence**  
Show a cell forecast, network/site risk and early-warning register. Explain the selected model and holdout error without implying guaranteed future accuracy.

**2:45–3:30 — Recommendations and scenarios**  
Show a context-aware diagnosis and compare baseline with hypothetical traffic-shift/capacity-uplift sensitivities.

**3:30–4:00 — Action tracking**  
Show Planned/In progress/Implemented/Validated statuses, enter illustrative before/after KPI measurements, and export the action tracker CSV.

## Suggested closing statement

“CellCap AI demonstrates how RAN engineering knowledge can be combined with Python analytics and predictive modelling to move from congestion detection towards evidence-led capacity planning and measurable engineering follow-up. It is a local-first decision-support prototype using synthetic demonstration data.”
