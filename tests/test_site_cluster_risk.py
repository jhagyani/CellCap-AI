import unittest
import numpy as np
import pandas as pd
from cellcap.forecasting.site_cluster_risk import build_predictive_site_cluster_risk

class SiteClusterRiskTests(unittest.TestCase):
    def history(self,start=70,n=100):
        d=pd.date_range('2026-01-01',periods=n,freq='D')
        return pd.DataFrame({'date':d,'bh_dl_prb_pct':np.clip(start+np.linspace(0,15,n)+np.sin(np.arange(n)),0,100),
          'bh_dl_traffic_gb':np.linspace(20,35,n),'bh_active_users':np.linspace(100,150,n)})
    def inventory(self):
        cells=pd.DataFrame({'Cell_ID':['A','B','C'],'Site_ID':['S1','S1','S2'],
          'Latitude':[13.0,13.001,13.02],'Longitude':[80.0,80.001,80.02]})
        return {'available':True,'cells':cells}
    def test_site_and_cluster_aggregation(self):
        f={'A':(self.history(82),),'B':(self.history(60),),'C':(self.history(85),)}
        r=build_predictive_site_cluster_risk(f,['A','B','C'],self.inventory(),7,80,1.5)
        self.assertTrue(r['available'],r.get('reason'))
        self.assertEqual(r['summary']['sites_assessed'],2)
        self.assertEqual(r['summary']['cells_forecast'],3)
        self.assertEqual(len(r['site_daily']),14)
        self.assertEqual(len(r['cluster_summary']),2)
    def test_insufficient_history_is_excluded(self):
        f={'A':(self.history(n=30),)}
        r=build_predictive_site_cluster_risk(f,['A'],self.inventory(),7,80,1.5)
        self.assertFalse(r['available'])
        self.assertEqual(len(r['excluded']),1)
    def test_invalid_radius_rejected(self):
        f={'A':(self.history(),)}
        r=build_predictive_site_cluster_risk(f,['A'],self.inventory(),7,80,0)
        self.assertFalse(r['available'])
if __name__=='__main__': unittest.main()
