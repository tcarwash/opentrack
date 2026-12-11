import unittest
import numpy as np
from segment_frames import axis_estimate,frame_from_vectors,torso_proxy,bend_plane_proxy,rotation_distance

class SegmentTests(unittest.TestCase):
    def test_axis_only(self):
        a=axis_estimate([0,0,0],[0,.3,0])
        self.assertFalse(a.twist_observable)
        np.testing.assert_allclose(a.axis,[0,1,0])
        self.assertIsNone(axis_estimate([0,0,0],[0,.001,0]))
    def test_frame_right_handed(self):
        f=frame_from_vectors([1,0,0],[0,1,0])
        np.testing.assert_allclose(f.rotation,np.eye(3))
        self.assertAlmostEqual(np.linalg.det(f.rotation),1.)
        self.assertAlmostEqual(rotation_distance(f.rotation,f.rotation),0.)
    def test_degenerate_bend(self):
        self.assertIsNone(bend_plane_proxy([0,0,0],[0,1,0],[0,2,.01]))
    def test_rigid_equivariance(self):
        j=dict(left_hip=[-.2,0,0],right_hip=[.2,0,0],left_shoulder=[-.25,.5,0],right_shoulder=[.25,.5,0])
        r=np.array([[0,0,1],[0,1,0],[-1,0,0]])
        f=torso_proxy(j); g=torso_proxy({k:r@v+[2,3,4] for k,v in j.items()})
        np.testing.assert_allclose(g.rotation,r@f.rotation,atol=1e-12)
        self.assertIsNone(torso_proxy({}))
