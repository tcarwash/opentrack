import unittest
import numpy as np
from spatial import JointObservation,reconstruct,Camera
from simulate import rig,benchmark

class SpatialTests(unittest.TestCase):
    def setUp(self):
        self.cams=rig(4); self.x=np.array([.2,1.1,.3])
    def o(self,i,depth=True,offset=0.,t=0.,noise=(0,0)):
        c=self.cams[i]; uv,z=c.project(self.x)
        return JointObservation(c,tuple(uv+noise),t,depth_m=z+offset if depth else None)
    def test_roundtrip_rotated(self):
        for c in self.cams:
            uv,z=c.project(self.x)
            np.testing.assert_allclose(c.backproject(uv,z),self.x,atol=1e-10)
    def test_single_rgbd(self):
        e=reconstruct([self.o(0)])
        self.assertEqual(e.kind,'depth')
        np.testing.assert_allclose(e.position_m,self.x,atol=1e-10)
    def test_single_rgb(self):
        self.assertIsNone(reconstruct([self.o(0,False)]))
    def test_mixed(self):
        e=reconstruct([self.o(0),self.o(1,False)])
        self.assertEqual(e.kind,'rgbd_fused')
        np.testing.assert_allclose(e.position_m,self.x,atol=1e-10)
    def test_prefer_rgb(self):
        e=reconstruct([self.o(0),self.o(1,False)],depth_blend=0.)
        self.assertEqual(e.kind,"triangulated")
        np.testing.assert_allclose(e.position_m,self.x,atol=1e-10)
        self.assertEqual(reconstruct([self.o(0)],depth_blend=0.).kind,"depth")
    def test_bad_depth_with_rgb(self):
        e=reconstruct([self.o(0,offset=2.),self.o(1,False)])
        self.assertEqual(e.kind,'triangulated')
        np.testing.assert_allclose(e.position_m,self.x,atol=1e-10)
    def test_invalid_depth(self):
        self.assertIsNone(reconstruct([self.o(0,offset=-100.)]))
        self.assertIsNone(reconstruct([self.o(0,offset=np.nan)]))
    def test_skew(self):
        self.assertIsNone(reconstruct([self.o(0),self.o(1,t=.1)]))
    def test_depth_conflict_no_rgb_geometry(self):
        c=self.cams[0]; uv,z=c.project(self.x)
        other=Camera('same_view',c.K,c.R,c.t)
        self.assertIsNone(reconstruct([self.o(0),JointObservation(other,tuple(uv),0.,depth_m=z+1)]))
    def test_bad_calibration(self):
        c=self.cams[0]
        with self.assertRaises(ValueError):
            Camera('bad',c.K,-c.R,c.t)
    def test_sim_reproducible(self):
        a=benchmark(3,(0,),frames=5); b=benchmark(3,(0,),frames=5)
        self.assertEqual(a,b); self.assertGreater(a['coverage'],.5)
        self.assertLess(a['median_error_cm'],5)

if __name__=='__main__': unittest.main()
