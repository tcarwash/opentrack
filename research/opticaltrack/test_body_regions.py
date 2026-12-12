import unittest
import numpy as np
from body_regions import RegionBodyDetector
from test_body_live import pose
class Model:
    diagnostics={}
    def __init__(self):self.full=0;self.reused=0;self.fail=False
    def infer(self,rgb):
        self.full+=1;self.accepted_regions=[np.array([100,80,200,240,150,160,150,40,150,80,150,30,.9])]
        return [pose(150)]
    def infer_regions(self,bgr,regions):
        self.reused+=1
        if self.fail:return []
        return [pose(155)]
class RegionTests(unittest.TestCase):
    def test_periodic_and_failure(self):
        m=Model();h=RegionBodyDetector(m,clock=lambda:0.)
        a=np.zeros((480,640,3),np.uint8)
        self.assertEqual(len(h.infer(a)),1)
        h.infer(a);self.assertEqual(h.diagnostics['region_mode'],'reused')
        self.assertAlmostEqual(h.previous[0][1][4],155)
        h.infer(a);h.infer(a)
        self.assertEqual((m.full,m.reused),(2,2))
        m.fail=True;h.infer(a)
        self.assertEqual(h.diagnostics['region_mode'],'full_fallback')
    def test_age_and_shape(self):
        t=[0.];m=Model();h=RegionBodyDetector(m,clock=lambda:t[0])
        a=np.zeros((480,640,3),np.uint8);h.infer(a)
        t[0]=.4;h.infer(a)
        h.infer(a[:400]);self.assertEqual(m.full,3)
