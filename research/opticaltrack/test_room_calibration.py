import unittest
import importlib.util
import numpy as np
from room_calibration import estimate_extrinsics

@unittest.skipUnless(importlib.util.find_spec('cv2'),'optional OpenCV')
class RoomCalibrationTests(unittest.TestCase):
    def setUp(self):
        import cv2
        self.x=np.array([[a,b,c] for a in (-.4,.4) for b in (-.4,.4) for c in (-.2,.2)])
        self.y=self.x*.6+[.06,.03,.05]
        self.K=np.array([[620.,0,320],[0,620.,240],[0,0,1.]])
        self.d=(.1,-.03,.001,-.002,0.)
        self.rv=np.array([.08,-.12,.04]); self.t=np.array([.02,.03,2.5])
        self.r=cv2.Rodrigues(self.rv)[0]
        self.u=cv2.projectPoints(self.x,self.rv,self.t,self.K,np.array(self.d))[0].reshape(-1,2)
        self.v=cv2.projectPoints(self.y,self.rv,self.t,self.K,np.array(self.d))[0].reshape(-1,2)
    def test_recover_and_validate(self):
        fit=estimate_extrinsics('a',self.K,self.d,640,480,self.x,self.u,self.y,self.v)
        self.assertIsNotNone(fit)
        np.testing.assert_allclose(fit.calibration.camera.R,self.r,atol=1e-4)
        np.testing.assert_allclose(fit.calibration.camera.t,self.t,atol=1e-4)
        self.assertLess(fit.validation_max_px,.01)
    def test_bad_validation(self):
        self.assertIsNone(estimate_extrinsics('a',self.K,self.d,640,480,self.x,self.u,self.y,self.v+12))
    def test_overlap(self):
        with self.assertRaises(ValueError):
            estimate_extrinsics('a',self.K,self.d,640,480,self.x,self.u,self.x,self.u)
