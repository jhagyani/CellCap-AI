import unittest
import pandas as pd
from cellcap.forecasting.recommendations import build_engineering_recommendations

class RecommendationTests(unittest.TestCase):
    def warning_data(self):
        cells = pd.DataFrame([
            {'Cell_ID':'A','Priority':'P1','Persistent risk':'Yes','Risk days':7,'Days until first crossing':1,'Peak forecast PRB (%)':98.5,'Early-warning score':98.1},
            {'Cell_ID':'B','Priority':'P2','Persistent risk':'No','Risk days':2,'Days until first crossing':5,'Peak forecast PRB (%)':85,'Early-warning score':55},
            {'Cell_ID':'C','Priority':'No warning','Persistent risk':'Not applicable','Risk days':0,'Days until first crossing':None,'Peak forecast PRB (%)':70,'Early-warning score':0},
        ])
        return {'available':True,'cell_warnings':cells}

    def test_creates_explainable_recommendations(self):
        forecasts = pd.DataFrame({'Cell_ID':['A','B','C'],'Site_ID':['S1','S1','S2'],'Spatial group':['G1','G1','G2']})
        r = build_engineering_recommendations(self.warning_data(), forecasts)
        self.assertTrue(r['available'])
        self.assertEqual(r['summary']['cells_reviewed'],3)
        self.assertEqual(r['summary']['immediate'],1)
        self.assertIn('Implementation prerequisites',r['recommendations'].columns)
        self.assertEqual(r['recommendations'].iloc[0]['Cell_ID'],'A')

    def test_unavailable_warning_data(self):
        r = build_engineering_recommendations({'available':False})
        self.assertFalse(r['available'])

    def test_persistent_and_intermediate_actions_differ(self):
        r = build_engineering_recommendations(self.warning_data())
        d = r['recommendations'].set_index('Cell_ID')
        self.assertIn('persistent',d.loc['A','Recommendation category'].lower())
        self.assertIn('near-term',d.loc['B','Recommendation category'].lower())

if __name__ == '__main__': unittest.main()
