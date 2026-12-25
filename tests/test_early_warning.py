import unittest
import pandas as pd
from cellcap.forecasting.early_warning import classify_early_warnings

class EarlyWarningTests(unittest.TestCase):
    def frame(self):
        dates=pd.date_range('2026-12-01',periods=14,freq='D')
        rows=[]
        profiles={'A':[70,72,81,83,84,85,86,87,88,89,90,91,92,93],
                  'B':[70,71,72,73,74,75,76,77,78,79,80,81,82,83],
                  'C':[60]*14}
        for cid,vals in profiles.items():
            for date,val in zip(dates,vals):
                rows.append({'date':date,'Cell_ID':cid,'predicted_bh_dl_prb_pct':val,
                             'At risk':val>=80,'Site_ID':'S1' if cid in ('A','B') else 'S2',
                             'Spatial group':'G1' if cid in ('A','B') else 'G2'})
        return pd.DataFrame(rows)

    def test_cell_warning_categories_and_persistence(self):
        r=classify_early_warnings(self.frame(),14,80)
        self.assertTrue(r['available'])
        a=r['cell_warnings'].set_index('Cell_ID').loc['A']
        self.assertEqual(a['Priority'],'P1')
        self.assertEqual(a['Persistent risk'],'Yes')
        c=r['cell_warnings'].set_index('Cell_ID').loc['C']
        self.assertEqual(c['Priority'],'No warning')

    def test_site_and_geo_rollups(self):
        r=classify_early_warnings(self.frame(),14,80)
        self.assertEqual(set(r['site_warnings']['Site_ID']),{'S1','S2'})
        self.assertEqual(set(r['cluster_warnings']['Spatial group']),{'G1','G2'})

    def test_bad_horizon_rejected(self):
        r=classify_early_warnings(self.frame(),10,80)
        self.assertFalse(r['available'])

if __name__=='__main__': unittest.main()
