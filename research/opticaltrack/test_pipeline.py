import unittest
import numpy as np
from simulate import rig
from calibration import Calibration,CalibratedCamera
from pipeline import Pipeline,Landmark

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.cal=Calibration([CalibratedCamera(c,640,480) for c in rig(3)])
        self.pipe=Pipeline(self.cal,'cam0')
        self.point=np.array([0.,1.,0.])
    def add(self,c,i,t):
        p,_=c.camera.project(self.point)
        self.pipe.push(c.camera.camera_id,i,t,{'head':Landmark(tuple(p))})
    def test_metric_reconstruction_and_tracking(self):
        for i in range(2):
            for c in self.cal.cameras: self.add(c,i,i/30)
            r=self.pipe.step()
            np.testing.assert_allclose(r.observations['head'].position_m,self.point,atol=1e-8)
        self.assertEqual(r.tracks['head'].kind,'observation')
        self.assertIsNone(self.pipe.step())
    def test_skew_rejects_monocular(self):
        for i,c in enumerate(self.cal.cameras): self.add(c,0,i*.025)
        r=self.pipe.step()
        self.assertEqual(r.cameras,('cam0',))
        self.assertIsNone(r.observations['head'])
    def test_arrival_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            self.pipe.push('cam0',0,0.,{},timestamp_kind='host_arrival')
