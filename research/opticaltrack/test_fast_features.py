import unittest,importlib.util
import numpy as np

@unittest.skipUnless(importlib.util.find_spec('cv2'),'OpenCV optional')
class FastTests(unittest.TestCase):
    def setUp(self):
        from feature_rigid_experiment import fixture,render
        from calibration import CalibratedCamera
        from spatial import Camera
        self.s=fixture();self.c=CalibratedCamera(Camera('a',[[900,0,400],[0,900,300],[0,0,1]],np.eye(3),[0,0,0]),800,600)
        self.p=np.array([0.,0.,.85])
        self.im=render(self.s,self.c,np.eye(3),self.p,np.random.default_rng(1),False,0)
    def test_crop_coordinates(self):
        from fast_features import FastTextureModel
        m=FastTextureModel(self.s)
        e=m.estimate(self.c,self.im,roi=(120,150,680,450))
        self.assertIsNotNone(e)
        np.testing.assert_allclose(e.position_m,self.p,atol=.005)
        self.assertIsNone(m.estimate(self.c,np.zeros_like(self.im)))
    def test_descriptors_and_copy(self):
        from fast_features import FastTextureModel
        for backend in ('sift','orb','akaze'):
            m=FastTextureModel(self.s,backend)
            clone=m.recognition_copy()
            np.testing.assert_array_equal(clone.xyz,m.xyz)
            np.testing.assert_array_equal(clone.descriptors,m.descriptors)
            self.assertIsNot(clone.detector,m.detector)
            self.assertIsNone(m.estimate(self.c,np.zeros_like(self.im)))
    def test_roi_fallback_and_loss(self):
        from fast_features import FastTextureModel,CroppedHybrid,search_region
        m=FastTextureModel(self.s);h=CroppedHybrid(m,self.c,interval=1)
        self.assertIsNotNone(h.update(self.im,0.))
        # Deliberately stale hint; force a wrong region outside object.
        h.pixels=np.tile([50.,50.],(len(h.pixels),1))
        self.assertIsNotNone(h._detect(self.im))
        self.assertEqual(h.fallbacks,1)
        self.assertIsNone(h.update(np.zeros_like(self.im),.033))
        self.assertIsNone(search_region(np.zeros((2,2)),800,600))
