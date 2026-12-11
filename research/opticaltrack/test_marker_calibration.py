import importlib.util,tempfile,unittest
from pathlib import Path
import numpy as np
from marker_calibration import marker_corners,print_sheet

class MarkerGeometryTests(unittest.TestCase):
    def test_corners_and_axes(self):
        p=marker_corners([0,0,0],[1,0,0],[0,1,0],.1)
        np.testing.assert_allclose(p,[[-.05,.05,0],[.05,.05,0],[.05,-.05,0],[-.05,-.05,0]])
        with self.assertRaises(ValueError): marker_corners([0,0,0],[1,0,0],[1,0,0],.1)

@unittest.skipUnless(importlib.util.find_spec('cv2'),'optional OpenCV')
class MarkerImageTests(unittest.TestCase):
    def test_rendered_fit(self):
        from marker_calibration_experiment import run
        r=run(); self.assertTrue(r['bad_holdout_rejected'])
        self.assertLess(r['heldout_max_px'],3.)
        self.assertLess(r['camera_center_error_mm'],30.)
    def test_sheet(self):
        import xml.etree.ElementTree as ET
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'sheet.svg'; print_sheet(p)
            root=ET.parse(p).getroot()
            self.assertEqual(root.attrib['width'],'210mm')
            self.assertIn('100 mm',p.read_text())
