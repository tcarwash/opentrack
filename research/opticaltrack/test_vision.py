import unittest
import importlib.util
import numpy as np
from vision import track_flow,rigid_pose,detect_markers

@unittest.skipUnless(importlib.util.find_spec('cv2'),'optional OpenCV not installed')
class VisionTests(unittest.TestCase):
    def test_marker_and_flow(self):
        import cv2
        a=np.full((200,200),255,np.uint8)
        a[50:150,50:150]=cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),7,100)
        a=cv2.cvtColor(a,cv2.COLOR_GRAY2RGB)
        pts=detect_markers(a)[7]
        b=cv2.warpAffine(a,np.float32([[1,0,3],[0,1,4]]),(200,200),borderValue=(255,255,255))
        q,v=track_flow(a,b,pts)
        self.assertTrue(v.all())
        np.testing.assert_allclose(q,pts+[3,4],atol=.15)
    def test_planar_pose_rejected(self):
        self.assertIsNone(rigid_pose(np.zeros((8,3)),np.zeros((8,2)),np.eye(3)))
