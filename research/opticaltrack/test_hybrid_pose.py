import unittest
from types import SimpleNamespace
import numpy as np
from hybrid_pose import HybridPose

class FakeDetector:
    def __init__(self): self.fail=False
    def infer(self,rgb):
        return [] if self.fail else [SimpleNamespace(pixels=np.tile([20.,20.,.9,.9],(33,1)))]

def good_flow(a,b,p):
    return p+1,np.ones(len(p),bool)
def bad_flow(a,b,p):
    return p,np.zeros(len(p),bool)

class HybridTests(unittest.TestCase):
    def setUp(self): self.im=np.zeros((100,100,3),np.uint8)
    def test_refresh_and_provenance(self):
        tr=HybridPose(FakeDetector(),max_interval=3,flow=good_flow)
        self.assertEqual(tr.update(self.im,0).kind,'detector')
        a=tr.update(self.im,.03); self.assertEqual(a.kind,'flow')
        self.assertAlmostEqual(a.detector_age_s,.03)
        self.assertTrue((a.pixels==21).all())
        self.assertEqual(tr.update(self.im,.06).kind,'flow')
        self.assertEqual(tr.update(self.im,.09).kind,'detector')
        self.assertEqual(tr.detector_calls,2)
    def test_failed_reacquisition_clears_stale_state(self):
        d=FakeDetector(); tr=HybridPose(d,flow=bad_flow)
        tr.update(self.im,0); d.fail=True
        a=tr.update(self.im,.03)
        self.assertEqual(a.kind,'unavailable'); self.assertFalse(a.valid.any())
        self.assertTrue(np.isnan(a.pixels).all())
        d.fail=False; self.assertEqual(tr.update(self.im,.06).kind,'detector')
    def test_age_and_shape(self):
        tr=HybridPose(FakeDetector(),max_interval=100,max_age_s=.1,flow=good_flow)
        tr.update(self.im,0)
        self.assertEqual(tr.update(self.im,.11).reason,'scheduled')
        self.assertEqual(tr.update(self.im[:80],.14).reason,'shape_change')
        with self.assertRaises(ValueError): tr.update(self.im,.14)
