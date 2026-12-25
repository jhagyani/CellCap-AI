import unittest
import numpy as np
import pandas as pd
from cellcap.forecasting.network_risk import build_network_predictive_risk
class Tests(unittest.TestCase):
 def history(self,n=100,start=72):
  d=pd.date_range('2026-01-01',periods=n,freq='D'); p=start+np.linspace(0,12,n)+1.5*np.sin(np.arange(n)*2*np.pi/7)
  return pd.DataFrame({'date':d,'bh_dl_prb_pct':np.clip(p,0,100),'bh_dl_traffic_gb':np.linspace(20,35,n),'bh_active_users':np.linspace(100,150,n)})
 def test_daily_register(self):
  r=build_network_predictive_risk({'A':(self.history(100,75),),'B':(self.history(100,40),)},['A','B'],7,80)
  self.assertTrue(r['available'],r.get('reason')); self.assertEqual(len(r['daily']),7); self.assertEqual(r['summary']['cells_evaluated'],2)
 def test_insufficient_history(self):
  r=build_network_predictive_risk({'A':(self.history(30),)},['A'],7,80); self.assertFalse(r['available']); self.assertEqual(len(r['excluded']),1)
 def test_horizon(self):
  r=build_network_predictive_risk({'A':(self.history(),)},['A'],14,80); self.assertTrue(r['available'],r.get('reason')); self.assertEqual(r['summary']['horizon_days'],14)
if __name__=='__main__': unittest.main()
