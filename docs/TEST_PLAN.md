# CellCap AI — Final Acceptance Checklist

## Launch and inputs
- [ ] App starts with the documented Windows command and remains running in PowerShell.
- [ ] KPI sample workbook loads and the main dashboard renders.
- [ ] Bundled inventory is automatically selected when no replacement is uploaded.
- [ ] Bundled inventory validation reports 8 cells, 4 sites, 14 neighbor relations and 8 matched KPI cells.
- [ ] Uploading a different inventory workbook overrides the bundled default.
- [ ] Clearing/restarting without a replacement returns to the bundled default.

## Existing analysis
- [ ] Network overview, heatmap, cell intelligence and RCA render.
- [ ] Cluster analysis and simultaneous hotspot register render.
- [ ] Geospatial sector and neighbor context render.
- [ ] Predictive cell/network/site/cluster views render.
- [ ] Context-aware recommendations and action plans render.
- [ ] Intervention sensitivity chart/register and CSV export work.
- [ ] Engineering action tracker supports editing, impact calculations and CSV export/re-upload.

## Automated checks
```powershell
python -m unittest discover -s tests -v
python -m compileall -q app.py cellcap tests
```

## Interpretation checks
- [ ] Synthetic data are labelled as hypothetical.
- [ ] Neighbor links are not presented as proof of feasible traffic transfer.
- [ ] Scenario assumptions are clearly labelled as hypothetical.
- [ ] Before/after KPI differences are not described as causal proof.
- [ ] Recommendations are reviewed by qualified RAN engineering personnel before operational use.
