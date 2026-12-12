import unittest,importlib.util
import numpy as np

@unittest.skipUnless(importlib.util.find_spec('cv2'),'OpenCV optional')
class HybridTests(unittest.TestCase):
    def test_refresh_loss_and_recovery(self):
        from feature_rigid_experiment import fixture,render
        from feature_rigid import TextureModel
        from hybrid_rigid import HybridRigid
        from calibration import CalibratedCamera
        from spatial import Camera
        s=fixture();m=TextureModel(s);c=CalibratedCamera(Camera('a',[[900,0,400],[0,900,300],[0,0,1]],np.eye(3),[0,0,0]),800,600)
        im=render(s,c,np.eye(3),np.array([0,0,.85]),np.random.default_rng(1),False,0)
        h=HybridRigid(m,c)
        self.assertEqual(h.update(im,0.).kind,'texture_detection')
        self.assertEqual(h.update(im,.033).kind,'texture_flow')
        self.assertIsNone(h.update(np.zeros_like(im),.066))
        self.assertEqual(h.update(im,.10).kind,'texture_detection')
        with self.assertRaises(ValueError):h.update(im,.10)
