from cellcap.analytics.sector_styling import sector_color

def test_low_prb_sector_is_green_end_of_scale():
    fill, line = sector_color('Forecast peak PRB (%)', 20)
    assert fill.startswith('rgba(') and line.startswith('rgb(')
    assert fill != sector_color('Forecast peak PRB (%)', 95)[0]

def test_high_prb_sector_differs_from_low_prb():
    assert sector_color('Forecast peak PRB (%)', 95) != sector_color('Forecast peak PRB (%)', 20)

def test_non_prb_metric_uses_neutral_sector_style():
    assert sector_color('Technology', 1) == ('rgba(243,184,75,0.20)', 'rgba(243,184,75,0.85)')
