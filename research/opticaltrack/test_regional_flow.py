import unittest,importlib.util
import numpy as np
from regional_flow import regional_flow

@unittest.skipUnless(importlib.util.find_spec('cv2'),'OpenCV optional')
class RegionFlowTests(unittest.TestCase):
    def test_translation_and_coordinate_restoration(self):
        import cv2
        rng=np.random.default_rng(15)
        a=np.zeros((480,640,3),np.uint8)
        a[140:260,220:340]=rng.integers(0,256,(120,120,3),np.uint8)
        b=cv2.warpAffine(a,np.float32([[1,0,5],[0,1,-3]]),(640,480))
        p=np.array([(x,y) for x in range(235,330,15) for y in range(155,250,15)],float)
        q,g=regional_flow(a,b,p)
        self.assertGreaterEqual(g.sum(),40)
        np.testing.assert_allclose(q[g],p[g]+[5,-3],atol=.25)
        _,g=regional_flow(a,np.zeros_like(a),p)
        self.assertFalse(g.any())
    def test_bad_shape(self):
        with self.assertRaises(ValueError):regional_flow(np.zeros((20,20,3)),np.zeros((20,20,3)),np.zeros((12,2)))
