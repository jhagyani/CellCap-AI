# CellCap AI

**Predictive RAN Capacity Intelligence & Optimization Platform**  
*Predict. Diagnose. Plan. Validate.*

CellCap AI is an offline-first engineering decision-support application for LTE/5G busy-hour capacity analysis. It combines KPI analytics, congestion screening, geospatial site/cell context, predictive forecasting, evidence-linked engineering recommendations, intervention sensitivity scenarios and action/KPI outcome tracking.

> **Portfolio demonstration:** the included KPI and site/cell inventory workbooks contain synthetic hypothetical data. CellCap AI is an engineering decision-support prototype, not an OSS controller, automated configuration system or production capacity guarantee.

## Key capabilities

- **Network and cell intelligence:** busy-hour KPI processing, congestion screening, cell-level views and data-quality checks.
- **Congestion and cluster analysis:** heatmaps, simultaneous congestion hotspots, cluster comparisons and first-order capacity scenarios.
- **RAN engineering context:** site/cell inventory validation, sector azimuth visualization, directional neighbor references, inter-site distance and geospatial screening.
- **Predictive intelligence:** per-cell forecasting, model evaluation, network-wide risk, site/cluster risk and early-warning registers.
- **Context-aware recommendations:** differentiates persistent cell-localized, site-co-occurring and intermittent forecast pressure using available evidence.
- **Intervention sensitivity:** compares baseline, hypothetical traffic-shift, capacity-uplift and combined PRB scenarios.
- **Engineering action tracking:** Planned / In progress / Implemented / Validated lifecycle with baseline/post-action DL PRB and throughput measurements.
- **Engineering Copilot:** deterministic, evidence-grounded investigation support; optional LLM narrative functionality is separately configured.
- **Exports:** CSV registers and supported reporting outputs.

## Run locally on Windows

1. Download or clone this repository.
2. Open PowerShell in the repository folder.
3. Create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.port 8502
```

4. Keep PowerShell running and open `http://localhost:8502` in Chrome.

If the `py -3.11` launcher is unavailable, use an installed Python version supported by the dependencies and replace the first command with `python -m venv .venv`.

## Default demo inputs

The application includes:

- `CellCap_BH_Sample.xlsx` — synthetic busy-hour KPI sample workbook.
- `data/CellCap_AI_Demo_Site_Cell_Inventory.xlsx` — synthetic engineering inventory workbook.

The site/cell inventory loads automatically from the `data` folder when the app starts. The sidebar **Site & Cell Inventory (.xlsx)** uploader remains available; a workbook selected there takes precedence over the bundled default for that run. To return to the bundled inventory, clear the uploaded file or restart the app without selecting a replacement.

The bundled inventory contains 8 cells, 4 sites and 14 directional neighbor relations. Its identifiers match the sample KPI workbook. All locations and relations are illustrative only.

## Deploy on Streamlit Community Cloud

This repository is a **Streamlit application**, not a static website. Deploy it using Streamlit Community Cloud:

1. Push this repository to GitHub.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) using your GitHub account.
3. Select **Create app** and choose this repository, branch and `app.py` as the main file.
4. In Advanced settings, select a Python version compatible with the dependencies (Python 3.11).
5. Deploy the app and wait for dependency installation and startup.
6. Open the generated public app URL.

Do not commit API keys, passwords, private network data or real operator/customer information. If optional LLM features are enabled, configure credentials in Streamlit Cloud **App settings → Secrets**, not in source code.

### Deployment considerations

- The app's bundled sample KPI and inventory workbooks are included in the repository and can be read by the hosted app.
- Streamlit Community Cloud uses an ephemeral runtime. Files uploaded or edited during a session should not be treated as permanent storage. Download action-tracker CSV exports to preserve work.
- This is a demonstration using synthetic data. Do not upload confidential operator data to a public deployment.
- For a private/internal production deployment, review access control, data handling, secrets, persistence and infrastructure requirements separately.

## Input workbook contracts

### KPI workbook

The busy-hour KPI workbook retains the established `Daily_KPIs` and `Hourly_KPIs` structure. The `Hourly_KPIs` sheet includes the required timestamp, cell, PRB, active-user, traffic and throughput fields. See the sample workbook and in-app data-quality checks for exact expected column names.

### Site & Cell Inventory workbook

The separate inventory workbook contains four sheets:

- `Cell_Inventory` — cell/site identity, technology, band, coordinates, azimuth, PCI, frequency, bandwidth and antenna parameters.
- `Neighbor_Relations` — directional candidate neighbor relationships and validation notes.
- `Site_Inventory` — site identity, type, location and notes.
- `Data_Dictionary` — field descriptions and usage cautions.

`Cell_ID` is the join key between KPI and inventory data. Inventory records enrich analysis but do not prove RF coverage overlap, mobility success or traffic-transfer feasibility.

## Engineering interpretation and limitations

- Forecasts are estimates based on available historical KPI data; synthetic sample accuracy is not production accuracy.
- Forecast risk/threshold exposure is a screening indicator, not a probability of congestion or guaranteed future outcome.
- The recommendation engine separates observed evidence from missing evidence. It does not claim a confirmed root cause when required measurements are absent.
- Site co-occurrence is descriptive and does not establish a shared hardware bottleneck.
- Neighbor relations are candidate references, not proof of mobility eligibility or load-transfer feasibility.
- Intervention scenarios are first-order sensitivity calculations, not validated RF/network simulations.
- Before/after KPI differences are observed changes, not causal attribution. Compare equivalent busy-hour windows and account for traffic mix, RF conditions, alarms and concurrent changes.
- Validate all engineering proposals against live OSS counters, vendor documentation, RF conditions, spectrum, hardware, transport and operational approvals.

## Repository structure

```text
.
├── app.py
├── requirements.txt
├── CellCap_BH_Sample.xlsx
├── data/
│   └── CellCap_AI_Demo_Site_Cell_Inventory.xlsx
├── cellcap/
│   ├── analytics/
│   ├── forecasting/
│   ├── inventory/
│   └── ...
├── tests/
├── docs/
├── LICENSE
└── .gitignore
```

## Testing

Run the automated test suite locally:

```powershell
python -m unittest discover -s tests -v
```

## License

Released under the MIT License. See `LICENSE`.
