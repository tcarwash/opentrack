import unittest,importlib.util
import numpy as np
from feature_rigid import TextureModel

@unittest.skipUnless(importlib.util.find_spec('cv2'),'OpenCV optional')
class FeatureTests(unittest.TestCase):
    def test_known_texture_and_absent(self):
        from feature_rigid_experiment import fixture,render
        from calibration import CalibratedCamera
        from spatial import Camera
        s=fixture();model=TextureModel(s)
        c=CalibratedCamera(Camera('a',[[900,0,400],[0,900,300],[0,0,1]],np.eye(3),[0,0,0]),800,600)
        p=np.array([0.,0.,.85]);im=render(s,c,np.eye(3),p,np.random.default_rng(1),False,0)
        e=model.estimate(c,im);self.assertIsNotNone(e)
        np.testing.assert_allclose(e.position_m,p,atol=.015)
        self.assertIsNone(model.estimate(c,np.zeros((600,800,3),np.uint8)))
        single=render(s[:1],c,np.eye(3),p,np.random.default_rng(1),False,0)
        self.assertIsNone(model.estimate(c,single))
    def test_coplanar(self):
        from feature_rigid_experiment import fixture
        s=fixture();s[1][1][:,2]=s[0][1][0,2]
        with self.assertRaises(ValueError):TextureModel(s)
