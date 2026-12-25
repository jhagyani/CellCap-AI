from __future__ import annotations
import pandas as pd
from cellcap.forecasting.predictive import evaluate_predictive_horizon

def build_network_predictive_risk(forecasts: dict, cell_ids: list[str], horizon: int = 7, threshold: float = 80.0) -> dict:
    rows, daily_frames, excluded = [], [], []
    for cell_id in cell_ids:
        try:
            history = forecasts[str(cell_id)][0].copy()
            history.attrs["screening_threshold"] = float(threshold)
            result = evaluate_predictive_horizon(history, int(horizon))
            if not result.get("available"):
                excluded.append({"Cell ID": str(cell_id), "Reason": result.get("reason", "Unavailable")}); continue
            fc = result["forecast"].copy(); fc["Cell ID"] = str(cell_id)
            fc["At/above threshold"] = fc["predicted_bh_dl_prb_pct"] >= float(threshold)
            daily_frames.append(fc[["date", "Cell ID", "predicted_bh_dl_prb_pct", "At/above threshold"]])
            rows.append({"Cell ID": str(cell_id), "Forecast peak PRB (%)": float(result["peak_prb_pct"]),
                "Days at/above threshold": int(result["days_at_or_above_threshold"]), "First risk date": result["first_risk_date"],
                "Recent trend (pp/day)": float(result["recent_trend_pp_per_day"]), "Trend": result["trend_label"],
                "Selected model": result["evaluation"]["selected_model"], "Holdout MAE (pp)": float(result["evaluation"]["holdout_mae"])})
        except Exception as exc:
            excluded.append({"Cell ID": str(cell_id), "Reason": f"Evaluation failed: {exc}"})
    if not rows:
        return {"available": False, "reason": "No selected cells have sufficient history for this forecast horizon.", "excluded": pd.DataFrame(excluded)}
    register = pd.DataFrame(rows).sort_values(["Days at/above threshold", "Forecast peak PRB (%)"], ascending=False).reset_index(drop=True)
    daily = pd.concat(daily_frames, ignore_index=True)
    daily_summary = daily.groupby("date", as_index=False).agg(**{
        "Cells forecast": ("Cell ID", "nunique"), "Cells at/above threshold": ("At/above threshold", "sum"),
        "Mean forecast PRB (%)": ("predicted_bh_dl_prb_pct", "mean"), "Maximum forecast PRB (%)": ("predicted_bh_dl_prb_pct", "max")})
    daily_summary["At-risk cell share (%)"] = 100*daily_summary["Cells at/above threshold"]/daily_summary["Cells forecast"].clip(lower=1)
    summary = {"cells_evaluated": int(len(register)), "cells_excluded": int(len(excluded)),
        "cells_with_any_risk": int((register["Days at/above threshold"]>0).sum()),
        "maximum_at_risk_cells": int(daily_summary["Cells at/above threshold"].max()),
        "peak_at_risk_share_pct": float(daily_summary["At-risk cell share (%)"].max()),
        "threshold_pct": float(threshold), "horizon_days": int(horizon)}
    return {"available": True, "summary": summary, "register": register, "daily": daily_summary, "excluded": pd.DataFrame(excluded)}
