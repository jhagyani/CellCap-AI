import unittest
import pandas as pd
from cellcap.forecasting.action_planner import build_optimization_action_plan

class ActionPlannerTests(unittest.TestCase):
    def sample(self):
        return pd.DataFrame([
          {"Cell_ID":"A","Site_ID":"S1","Spatial group":"G1","Priority":"P1","Recommendation category":"Immediate · persistent capacity pressure","Engineering recommendation":"Investigate now","Supporting evidence":"Crosses in 1 day; peak 98%","Suggested investigation steps":"Check counters","Implementation prerequisites":"RF and spectrum review","Post-investigation validation":"Compare PRB and throughput","Expected benefit (qualitative)":"Potential sustained pressure reduction"},
          {"Cell_ID":"B","Site_ID":"S1","Spatial group":"G1","Priority":"P2","Recommendation category":"Near-term planning","Engineering recommendation":"Prepare options","Supporting evidence":"Crosses in 5 days","Suggested investigation steps":"Review trends","Implementation prerequisites":"Refresh KPI","Post-investigation validation":"Weekly review","Expected benefit (qualitative)":"Planning lead time"},
          {"Cell_ID":"C","Site_ID":"S2","Spatial group":"G2","Priority":"No warning","Recommendation category":"Monitor","Engineering recommendation":"Monitor","Supporting evidence":"No crossing","Suggested investigation steps":"Track PRB","Implementation prerequisites":"Data quality","Post-investigation validation":"No crossing","Expected benefit (qualitative)":"Avoid unnecessary intervention"}
        ])
    def test_action_plan_summary_and_priority_order(self):
        r=build_optimization_action_plan(self.sample())
        self.assertTrue(r["available"])
        self.assertEqual(r["summary"]["actions_planned"],3)
        self.assertEqual(r["summary"]["immediate"],1)
        self.assertEqual(r["plans"].iloc[0]["Cell_ID"],"A")
    def test_required_action_fields(self):
        r=build_optimization_action_plan(self.sample())
        row=r["plans"].iloc[0]
        for col in ["Suggested owner role","Action window","Action plan","Dependencies and inputs","Post-action KPI validation"]:
            self.assertTrue(str(row[col]))
    def test_empty_input_rejected(self):
        r=build_optimization_action_plan(pd.DataFrame())
        self.assertFalse(r["available"])
    def test_missing_columns_rejected(self):
        r=build_optimization_action_plan(pd.DataFrame({"Cell_ID":["A"]}))
        self.assertFalse(r["available"])
if __name__=="__main__": unittest.main()
