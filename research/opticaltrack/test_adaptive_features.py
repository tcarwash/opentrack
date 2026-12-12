import unittest,importlib.util
import numpy as np

@unittest.skipUnless(importlib.util.find_spec('cv2'),'OpenCV optional')
class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        from feature_rigid_experiment import fixture,render
        from calibration import CalibratedCamera
        from spatial import Camera
        from fast_features import FastTextureModel
        self.s=fixture();self.c=CalibratedCamera(Camera('a',[[900,0,400],[0,900,300],[0,0,1]],np.eye(3),[0,0,0]),800,600)
        self.m=FastTextureModel(self.s,'akaze')
        self.im=render(self.s,self.c,np.eye(3),np.array([0.,0.,.85]),np.random.default_rng(1),False,0)
    def test_worker_region_fallback(self):
        from adaptive_features import RegionRecognizer
        h=RegionRecognizer(self.m,self.c)
        self.assertIsNotNone(h.infer(self.im))
        h.points=np.tile([50.,50.],(24,1))
        self.assertIsNotNone(h.infer(self.im))
        self.assertEqual(h.fallbacks,1)
        self.assertIsNone(h.infer(np.zeros_like(self.im)))
        self.assertIsNone(h.points)
    def test_adaptive_interval_and_gap(self):
        from adaptive_features import AdaptiveHybrid
        h=AdaptiveHybrid(self.m,self.c,interval=4)
        self.assertIsNotNone(h.update(self.im,0.))
        h.delta=np.array([20.,0.])
        self.assertIsNotNone(h.update(self.im,.033))
        self.assertEqual(h.interval,2)
        self.assertEqual(h.shortened,2) # startup has no support, then motion
        self.assertIsNotNone(h.update(self.im,.2))
        self.assertEqual(h.steps,0)
