import unittest
import pandas as pd
from cellcap.forecasting.action_tracking import prepare_action_tracker, assess_action_impact

class ActionTrackingTests(unittest.TestCase):
    def setUp(self):
        self.plans=pd.DataFrame([{
            "Cell_ID":"NR_109","Site_ID":"SITE_003","Priority":"P1",
            "Intervention category":"Site capacity assessment","Suggested owner role":"RAN Optimization Lead",
            "Action window":"Immediate review"
        }])
    def test_tracker_defaults_to_planned(self):
        t=prepare_action_tracker(self.plans)
        self.assertEqual(t.iloc[0]["Implementation status"],"Planned")
    def test_saved_tracker_values_are_restored(self):
        saved=pd.DataFrame([{"Cell_ID":"NR_109","Implementation status":"Implemented",
            "Baseline DL PRB (%)":98.5,"Post-action DL PRB (%)":75.0}])
        t=prepare_action_tracker(self.plans,saved)
        self.assertEqual(t.iloc[0]["Implementation status"],"Implemented")
        self.assertAlmostEqual(float(t.iloc[0]["Baseline DL PRB (%)"]),98.5)
    def test_impact_calculation(self):
        t=prepare_action_tracker(self.plans)
        t.loc[0,"Baseline DL PRB (%)"]=98.5
        t.loc[0,"Post-action DL PRB (%)"]=75.0
        t.loc[0,"Baseline DL user throughput (Mbps)"]=20.0
        t.loc[0,"Post-action DL user throughput (Mbps)"]=25.0
        out=assess_action_impact(t)
        self.assertAlmostEqual(out.iloc[0]["DL PRB change (pp)"],23.5)
        self.assertAlmostEqual(out.iloc[0]["DL user throughput change (%)"],25.0)
        self.assertIn("validation pending",out.iloc[0]["Impact assessment status"])
    def test_validated_status_is_reported(self):
        t=prepare_action_tracker(self.plans)
        t.loc[0,"Implementation status"]="Validated"
        t.loc[0,"Baseline DL PRB (%)"]=90
        t.loc[0,"Post-action DL PRB (%)"]=70
        out=assess_action_impact(t)
        self.assertEqual(out.iloc[0]["Impact assessment status"],"Validated measurements recorded")

if __name__=="__main__": unittest.main()
