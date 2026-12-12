import unittest
from types import SimpleNamespace
import numpy as np
from zoo_pose import ZooPose
from test_body_live import pose

class RobustTests(unittest.TestCase):
    def test_retry_retains_confidence_checks(self):
        model=ZooPose.__new__(ZooPose)
        model.robust=True;model.max_people=1
        row=np.zeros(13);row[4:8]=[150,160,150,80]
        model.det=SimpleNamespace(infer=lambda im:[row])
        calls=[]
        def infer(im,q):
            calls.append((float(im.mean()),q[7]))
            if len(calls)==1:return None
            p=pose(150)
            screen=np.zeros((39,5));screen[:33,[0,1,3,4]]=p.pixels
            body=np.zeros((39,3))
            return None,screen,body,None,None,.9
        model.pose=SimpleNamespace(infer=infer)
        out=model.infer(np.full((480,640,3),40,np.uint8))
        self.assertEqual(len(out),1)
        self.assertEqual(calls,[(72.,64.),(40.,80.)])
        self.assertEqual(model.diagnostics['pose_recovered'],1)
        self.assertEqual(model.diagnostics['pose_rejected'],1)
