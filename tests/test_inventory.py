import os, unittest
from cellcap.data.inventory import load_inventory, InventoryValidationError
ROOT=os.path.dirname(os.path.dirname(__file__))
class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.path='/mnt/data/cellcap_stage2/CellCap_AI_Demo_Site_Cell_Inventory.xlsx'
    def test_demo_inventory_matches_eight_kpi_cells(self):
        with open(self.path,'rb') as f: out=load_inventory(f.read(),['LTE_105','LTE_106','LTE_107','LTE_108','NR_109','NR_110','NR_111','NR_112'])
        self.assertTrue(out['available'],out['errors'])
        self.assertEqual(out['summary']['cells'],8)
        self.assertEqual(out['summary']['sites'],4)
        self.assertEqual(out['summary']['neighbors'],14)
        self.assertEqual(out['summary']['kpi_cells_matched'],8)
    def test_missing_required_sheet_is_rejected(self):
        import io, pandas as pd
        b=io.BytesIO()
        with pd.ExcelWriter(b,engine='openpyxl') as w: pd.DataFrame({'x':[1]}).to_excel(w,sheet_name='Other',index=False)
        with self.assertRaises(InventoryValidationError): load_inventory(b.getvalue())
    def test_kpi_cell_mismatch_is_blocking(self):
        with open(self.path,'rb') as f: out=load_inventory(f.read(),['LTE_105','MISSING_CELL'])
        self.assertFalse(out['available'])
        self.assertTrue(any('MISSING_CELL' in x for x in out['errors']))
if __name__=='__main__': unittest.main()
