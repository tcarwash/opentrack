import unittest
from dataclasses import replace
import numpy as np
from calibration import CalibratedCamera
from spatial import Camera,reconstruct
from simulate import rig
from pipeline import Landmark
from rigid_tracking import example_model,estimate_camera,fuse
from rgbd_capture import registered_mm,sample_depth,joint_observations,point_cloud

class RigidTests(unittest.TestCase):
    def test_world_pose_and_disagreement(self):
        model=example_model(); estimates=[]
        p=np.array([0.,1.,0.])
        for c in rig(3):
            cal=CalibratedCamera(c,640,480)
            obs={i:np.array([c.project(x+p)[0] for x in pts]) for i,pts in model.items()}
            e=estimate_camera(cal,model,obs,0.)
            self.assertIsNotNone(e);estimates.append(e)
        f=fuse(estimates);self.assertIsNotNone(f)
        np.testing.assert_allclose(f.position_m,p,atol=1e-5)
        np.testing.assert_allclose(f.rotation,np.eye(3),atol=1e-5)
        self.assertIsNone(fuse([estimates[0],replace(estimates[1],position_m=p+[.2,0,0])]))
        self.assertIsNone(fuse([estimates[0],replace(estimates[1],capture_s=.03)]))
    def test_one_marker_abstains(self):
        c=CalibratedCamera(rig(2)[0],640,480)
        self.assertIsNone(estimate_camera(c,example_model(),{10:np.zeros((4,2))},0.))

class DepthTests(unittest.TestCase):
    def frame(self,d=None,skew=0.):
        c=CalibratedCamera(Camera('depth',[[100,0,5],[0,100,5],[0,0,1]],np.eye(3),np.zeros(3)),11,11)
        z=np.full((11,11),2000.) if d is None else d
        return registered_mm(c,np.zeros((11,11,3),np.uint8),z,z>0,0.,skew,'test')
    def test_depth_and_metric(self):
        f=self.frame();self.assertEqual(sample_depth(f,(5,5)),2.)
        o=joint_observations(f,{'a':Landmark((5,5))})['a']
        np.testing.assert_allclose(reconstruct([o]).position_m,[0,0,2])
        p,col=point_cloud(f,stride=5);self.assertEqual(len(p),9);self.assertTrue(np.all(p[:,2]==2))
    def test_depth_boundary_and_skew(self):
        d=np.full((11,11),2000.);d[:,6:]=3000.
        self.assertIsNone(sample_depth(self.frame(d),(5,5)))
        self.assertIsNone(sample_depth(self.frame(skew=.03),(5,5)))
        d[5,5]=0;self.assertIsNone(sample_depth(self.frame(d),(5,5)))
