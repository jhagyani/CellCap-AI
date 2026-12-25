import io
import os
import unittest
from cellcap.data.loader import load_workbook
from cellcap.data.inventory import load_inventory

class BundledInventoryTests(unittest.TestCase):
    def test_bundled_inventory_matches_demo_kpi_cells(self):
        root=os.path.dirname(os.path.dirname(__file__))
        kpi_path=os.path.join(root,'CellCap_BH_Sample.xlsx')
        inventory_path=os.path.join(root,'data','CellCap_AI_Demo_Site_Cell_Inventory.xlsx')
        self.assertTrue(os.path.isfile(inventory_path))
        with open(kpi_path,'rb') as f:
            _, hourly, _=load_workbook(io.BytesIO(f.read()))
        with open(inventory_path,'rb') as f:
            result=load_inventory(f.read(),expected_cell_ids=hourly.cell_id.astype(str).unique().tolist())
        self.assertTrue(result['available'],result['errors'])
        self.assertEqual(result['summary']['cells'],8)
        self.assertEqual(result['summary']['sites'],4)
        self.assertEqual(result['summary']['neighbors'],14)
        self.assertEqual(result['summary']['kpi_cells_matched'],8)
        self.assertEqual(result['errors'],[])

if __name__=='__main__':
    unittest.main()
