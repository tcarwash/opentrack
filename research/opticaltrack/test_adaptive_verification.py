import unittest
from types import SimpleNamespace
import numpy as np
from verified_pose import VerifiedPose

class D:
    def infer(self,image):
        return [SimpleNamespace(pixels=np.tile([50.,50.,.9,.9],(33,1)))]

class AdaptiveVerificationTests(unittest.TestCase):
    def test_quiet_then_fast_refresh(self):
        im=np.zeros((120,120,3),np.uint8)
        class Flow:
            shift=0.
            def __call__(self,a,b,p):
                return p+[self.shift,0],np.ones(len(p),bool)
        f=Flow()
        tr=VerifiedPose(D(),max_interval=5,adaptive=True,flow=f)
        self.assertEqual(tr.update(im,0.).kind,'unavailable')
        self.assertEqual(tr.update(im,.033).kind,'detector')
        self.assertEqual(tr.update(im,.066).kind,'flow')
        f.shift=13.
        self.assertEqual(tr.update(im,.099).kind,'detector')
        self.assertEqual(tr.detector_calls,3)
