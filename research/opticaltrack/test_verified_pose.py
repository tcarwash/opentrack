import unittest
import numpy as np
from types import SimpleNamespace
from verified_pose import VerifiedPose

class D:
    x=20.
    def infer(self,img):
        return [SimpleNamespace(pixels=np.tile([self.x,20.,.9,.9],(33,1)))]

class VerifiedTests(unittest.TestCase):
    def test_confirmation_and_jump(self):
        im=np.zeros((100,100,3),np.uint8); d=D()
        tr=VerifiedPose(d,max_interval=1,flow=lambda a,b,p:(p,np.ones(len(p),bool)))
        self.assertEqual(tr.update(im,0.).kind,'unavailable')
        self.assertEqual(tr.update(im,.033).kind,'detector')
        d.x=80
        self.assertEqual(tr.update(im,.066).kind,'unavailable')
        self.assertEqual(tr.update(im,.099).kind,'detector')
    def test_flow_age(self):
        im=np.zeros((100,100,3),np.uint8); d=D()
        tr=VerifiedPose(d,max_interval=10,max_age_s=.07,flow=lambda a,b,p:(p,np.ones(len(p),bool)))
        tr.update(im,0.); tr.update(im,.033)
        self.assertEqual(tr.update(im,.066).kind,'flow')
        self.assertEqual(tr.update(im,.12).reason,'corroborated')
    def test_no_support(self):
        im=np.zeros((100,100,3),np.uint8)
        tr=VerifiedPose(D(),flow=lambda a,b,p:(p,np.zeros(len(p),bool)))
        tr.update(im,0.); self.assertEqual(tr.update(im,.033).kind,'unavailable')
