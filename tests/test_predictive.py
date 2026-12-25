import unittest
import numpy as np
import pandas as pd
from cellcap.forecasting.predictive import evaluate_predictive_horizon

class PredictiveTests(unittest.TestCase):
    def history(self, n=100):
        dates = pd.date_range("2026-01-01", periods=n, freq="D")
        prb = np.linspace(48, 78, n) + 2*np.sin(np.arange(n)*2*np.pi/7)
        return pd.DataFrame({"date": dates, "bh_dl_prb_pct": np.clip(prb,0,100), "bh_dl_traffic_gb": np.linspace(20,35,n), "bh_active_users": np.linspace(100,150,n)})
    def test_invalid_horizon(self):
        self.assertFalse(evaluate_predictive_horizon(self.history(),10)["available"])
    def test_history_gate(self):
        r=evaluate_predictive_horizon(self.history(70),28)
        self.assertFalse(r["available"]); self.assertIn("84",r["reason"])
    def test_14_day_output(self):
        r=evaluate_predictive_horizon(self.history(100),14)
        self.assertTrue(r["available"],r.get("reason")); self.assertEqual(len(r["forecast"]),14)
        self.assertIn(r["trend_label"],["Increasing","Decreasing","Relatively stable"])
if __name__ == "__main__": unittest.main()
