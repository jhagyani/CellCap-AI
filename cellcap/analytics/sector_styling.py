"""Color helpers for illustrative geospatial sector wedges."""
import numpy as np
from plotly.colors import sample_colorscale

def sector_color(metric_name, metric_value):
    """Return (fill, outline) for a sector using the selected cell metric."""
    try:
        value=float(metric_value)
    except (TypeError, ValueError):
        value=float('nan')
    if metric_name == 'Forecast peak PRB (%)' and np.isfinite(value):
        rgb=sample_colorscale('RdYlGn_r',[float(np.clip(value/100.0,0.0,1.0))])[0]
        return rgb.replace('rgb(', 'rgba(').replace(')', ',0.34)'), rgb
    return 'rgba(243,184,75,0.20)', 'rgba(243,184,75,0.85)'
