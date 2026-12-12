import unittest
import numpy as np
from head_preview import orientation,FACE
class HeadTests(unittest.TestCase):
    def test_synthetic_pose(self):
        import cv2
        from scipy.spatial.transform import Rotation
        k=np.array([[640.,0,320],[0,640,240],[0,0,1]])
        r=Rotation.from_euler('xyz',[10,-20,7],degrees=True)
        p=cv2.projectPoints(FACE,r.as_rotvec(),np.array([0.,0.,600.]),k,None)[0].reshape(5,2)
        e=orientation(p,640,480)
        self.assertIsNotNone(e)
        np.testing.assert_allclose([e['pitch_deg'],e['yaw_deg'],e['roll_deg']],[10,-20,7],atol=.1)
        self.assertFalse(e['metric'])
        self.assertIsNone(orientation(np.zeros((5,2)),640,480))
