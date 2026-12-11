import unittest
import numpy as np
from spatial import Camera,JointObservation
from uncertainty import stereo_covariance,gated_reconstruct

class UncertaintyTests(unittest.TestCase):
    def obs(self,baseline,depth=False):
        k=[[500,0,320],[0,500,240],[0,0,1]]
        x=np.array([0.,0.,2.])
        return [JointObservation(c,tuple(c.project(x)[0]),0.,depth_m=2. if depth and i==0 else None)
                for i,c in enumerate([Camera('a',k,np.eye(3),[0,0,0]),Camera('b',k,np.eye(3),[-baseline,0,0])])]
    def test_baseline_observability(self):
        a,b=self.obs(.03),self.obs(.8)
        ca=stereo_covariance([0,0,2],a);cb=stereo_covariance([0,0,2],b)
        self.assertGreater(np.linalg.eigvalsh(ca)[-1],100*np.linalg.eigvalsh(cb)[-1])
        self.assertIsNone(gated_reconstruct(a))
        self.assertIsNotNone(gated_reconstruct(b))
    def test_valid_depth(self):
        self.assertEqual(gated_reconstruct(self.obs(.03,True)).kind,'depth')
