import unittest
import numpy as np
from spatial import Camera,JointObservation
from rgbd_policy import depth_preferred

class DepthPolicyTests(unittest.TestCase):
    def test_weak_stereo_depth_support(self):
        k=[[120,0,80],[0,120,60],[0,0,1]]
        a=Camera('a',k,np.eye(3),[0,0,0])
        b=Camera('b',k,np.eye(3),[-.08,0,0])
        x=np.array([0.,0.,2.])
        u,_=a.project(x);v,_=b.project(x)
        e=depth_preferred([JointObservation(a,tuple(u),0.,depth_m=2.),JointObservation(b,tuple(v+[.25,0]),0.)])
        self.assertEqual(e.kind,'depth');self.assertEqual(e.camera_ids,('a',))
        np.testing.assert_allclose(e.position_m,x)
    def test_skew_rejected(self):
        a=Camera('a',np.eye(3),np.eye(3),[0,0,0])
        b=Camera('b',np.eye(3),np.eye(3),[-.08,0,0])
        self.assertIsNone(depth_preferred([JointObservation(a,(0,0),0.,depth_m=2.),JointObservation(b,(0,0),.03)]))
