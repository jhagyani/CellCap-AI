import unittest
import pandas as pd
from cellcap.forecasting.intervention_comparison import compare_intervention_scenarios

class InterventionComparisonTests(unittest.TestCase):
    def setUp(self):
        self.forecast=pd.DataFrame({
            "date":pd.date_range("2026-12-20",periods=7),
            "predicted_bh_dl_prb_pct":[82,85,90,95,98,96,94]
        })
    def test_returns_four_scenarios_and_baseline(self):
        r=compare_intervention_scenarios(self.forecast,80,0,10,10)
        self.assertTrue(r["available"])
        self.assertEqual(len(r["register"]),4)
        self.assertAlmostEqual(r["summary"]["baseline_peak"],98.0)
    def test_higher_capacity_reduces_first_order_prb(self):
        r=compare_intervention_scenarios(self.forecast,80,0,10,20)
        d=r["register"].set_index("Scenario")
        self.assertLess(d.loc["Capacity uplift sensitivity","Peak PRB (%)"],d.loc["Baseline","Peak PRB (%)"])
        self.assertLess(d.loc["Combined sensitivity","Peak PRB (%)"],d.loc["Traffic shift sensitivity","Peak PRB (%)"])
    def test_invalid_forecast_rejected(self):
        r=compare_intervention_scenarios(pd.DataFrame({"x":[1]}),80)
        self.assertFalse(r["available"])
    def test_out_of_range_assumption_rejected(self):
        r=compare_intervention_scenarios(self.forecast,80,0,120,10)
        self.assertFalse(r["available"])

if __name__=="__main__": unittest.main()
