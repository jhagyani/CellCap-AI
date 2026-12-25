# Hosted dashboard display and chart layout

The app applies a shared Plotly rendering helper so chart legends are placed horizontally below the plot area, with consistent margins and responsive sizing. This avoids clipping of legends that were previously placed at the right edge of the chart.

The hourly heatmap explicitly renders clock-hour category ticks and reserves rows for all 24 hours for each selected cell. If an hourly observation is absent in the input workbook, its heatmap row remains blank rather than disappearing. This distinguishes missing source data from hidden axis labels.

The geospatial map suppresses the generic circular cell-marker legend entry and retains the directional sector symbol as the cell legend item. Actual cell locations remain visible and selectable on the map.

After changing source files, commit and push the changes to GitHub. Streamlit Community Cloud will redeploy from the configured branch. If the browser continues to show old assets, wait for deployment to finish and hard-refresh the page.
