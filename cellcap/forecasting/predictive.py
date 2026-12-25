from __future__ import annotations
import numpy as np
import pandas as pd
from cellcap.forecasting.engine import evaluate_cell

SUPPORTED_HORIZONS = (7, 14, 28)

def evaluate_predictive_horizon(history: pd.DataFrame, horizon: int = 14) -> dict:
    """Evaluate a cell at a selected horizon using chronological model selection."""
    if horizon not in SUPPORTED_HORIZONS:
        return {"available": False, "reason": f"Choose one of {SUPPORTED_HORIZONS} days."}
    required = 28 + (2 * horizon)
    if len(history) < required:
        return {"available": False, "reason": f"{horizon}-day forecast requires at least {required} consecutive daily busy-hour records; this cell has {len(history)}."}
    try:
        ev = evaluate_cell(history, horizon=horizon)
    except Exception as exc:
        return {"available": False, "reason": f"Forecast evaluation unavailable: {exc}"}
    fc = ev["forecast"].copy()
    threshold = float(history.attrs.get("screening_threshold", 80))
    above = fc[fc["predicted_bh_dl_prb_pct"] >= threshold]
    first_risk_date = None if above.empty else above["date"].iloc[0]
    recent = history.sort_values("date").tail(min(14, len(history)))
    x = np.arange(len(recent), dtype=float)
    slope = float(np.polyfit(x, recent["bh_dl_prb_pct"].astype(float), 1)[0]) if len(recent) >= 3 else 0.0
    peak = float(fc["predicted_bh_dl_prb_pct"].max())
    return {"available": True, "horizon": horizon, "evaluation": ev, "forecast": fc,
        "peak_prb_pct": peak, "days_at_or_above_threshold": int((fc["predicted_bh_dl_prb_pct"] >= threshold).sum()),
        "first_risk_date": first_risk_date, "recent_trend_pp_per_day": slope,
        "trend_label": "Increasing" if slope > 0.25 else "Decreasing" if slope < -0.25 else "Relatively stable",
        "threshold": threshold,
        "uncertainty_note": "Forecast envelope is based on rolling-validation absolute errors; it is descriptive, not a calibrated prediction interval."}
