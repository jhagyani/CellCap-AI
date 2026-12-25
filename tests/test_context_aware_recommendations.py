import unittest
import pandas as pd
from cellcap.forecasting.recommendations import build_engineering_recommendations

class ContextAwareRecommendationTests(unittest.TestCase):
    def test_same_site_persistent_pressure_gets_site_level_diagnosis(self):
        dates=pd.date_range("2026-12-20",periods=7,freq="D")
        fc=pd.DataFrame([
            {"date":d,"Cell_ID":cid,"Site_ID":"S1","Spatial group":"G1",
             "predicted_bh_dl_prb_pct":95.0,"At risk":True}
            for cid in ["A","B"] for d in dates
        ])
        ew={"available":True,"cell_warnings":pd.DataFrame([{
            "Cell_ID":"A","Priority":"P1","Persistent risk":"Yes","Risk days":7,
            "Peak forecast PRB (%)":95.0,"Days until first crossing":1,
            "Early-warning score":98.0
        }])}
        result=build_engineering_recommendations(ew,fc)
        self.assertTrue(result["available"])
        row=result["recommendations"].iloc[0]
        self.assertIn("site-wide",row["Diagnosis type"])
        self.assertEqual(row["Peak same-site concurrent at-risk cells"],2)
        self.assertIn("S1",row["Engineering recommendation"])

    def test_cell_localized_pressure_when_no_same_site_context(self):
        ew={"available":True,"cell_warnings":pd.DataFrame([{
            "Cell_ID":"A","Priority":"P1","Persistent risk":"Yes","Risk days":7,
            "Peak forecast PRB (%)":96.0,"Days until first crossing":1,
            "Early-warning score":98.0
        }])}
        fc=pd.DataFrame([{"date":d,"Cell_ID":"A","predicted_bh_dl_prb_pct":96.0}
                         for d in pd.date_range("2026-12-20",periods=7)])
        row=build_engineering_recommendations(ew,fc)["recommendations"].iloc[0]
        self.assertIn("cell-localized",row["Diagnosis type"])

    def test_intermediate_site_cooccurrence_is_not_claimed_site_wide(self):
        dates=pd.date_range("2026-12-20",periods=7)
        fc=pd.DataFrame([
            {"date":d,"Cell_ID":cid,"Site_ID":"S1","Spatial group":"G1",
             "predicted_bh_dl_prb_pct":(95 if cid=="A" else 60),"At risk":(cid=="A")}
            for cid in ["A","B"] for d in dates
        ])
        ew={"available":True,"cell_warnings":pd.DataFrame([{
            "Cell_ID":"A","Priority":"P1","Persistent risk":"Yes","Risk days":7,
            "Peak forecast PRB (%)":95.0,"Days until first crossing":1,
            "Early-warning score":98.0
        }])}
        row=build_engineering_recommendations(ew,fc)["recommendations"].iloc[0]
        self.assertIn("partial site co-occurrence",row["Diagnosis type"].lower())

if __name__=="__main__": unittest.main()
