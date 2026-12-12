import unittest
import numpy as np
from async_body import AsyncBody
from async_inference import Result
from body_live import BodyLive
from test_body_live import Detector,pose

class Worker:
    def __init__(self):self.seq=0;self.result=None
    def submit(self,rgb,t):self.seq+=1;return self.seq
    def poll(self,*,after_sequence,now_capture_s,max_age_s):
        return self.result if self.result and self.result.sequence>after_sequence else None

def flow(a,b,p):return p+[2,0],np.ones(len(p),bool)
class AsyncBodyTests(unittest.TestCase):
    def test_delayed_two_bodies(self):
        w=Worker();h=AsyncBody(w,flow=flow)
        im=np.zeros((480,640,3),np.uint8)
        d=Detector();d.poses=[pose(150),pose(450)]
        rows=BodyLive(d).update(im,0)
        self.assertEqual(h.update(im,0),[])
        w.result=Result(1,0,0,rows,None)
        out=h.update(im,.03)
        self.assertEqual(len(out),2)
        self.assertEqual(out[0]['landmarks']['left_shoulder'][0],132)
        self.assertEqual(out[0]['kind'],'flow')
        self.assertEqual(out[0]['relative_body'],{})
        self.assertTrue(out[0]['relative_body_delayed'])
        w.result=Result(2,.03,0,[],None)
        self.assertEqual(h.update(im,.06),[])
    def test_expired_and_gap(self):
        w=Worker();h=AsyncBody(w,flow=flow)
        im=np.zeros((480,640,3),np.uint8)
        d=Detector();d.poses=[pose(150)]
        rows=BodyLive(d).update(im,0)
        h.update(im,0);w.result=Result(1,0,0,rows,None)
        self.assertEqual(h.update(im,.3),[])
    def test_failed_flow(self):
        w=Worker();h=AsyncBody(w,flow=lambda a,b,p:(p,np.zeros(len(p),bool)))
        im=np.zeros((480,640,3),np.uint8)
        d=Detector();d.poses=[pose(150)]
        rows=BodyLive(d).update(im,0)
        h.update(im,0);w.result=Result(1,0,0,rows,None)
        out=h.update(im,.03)
        self.assertEqual(len(out),1)
        self.assertEqual(out[0]['kind'],'delayed_detection')
        self.assertEqual(out[0]['landmarks'],{})
        self.assertIsNone(out[0]['box'])
        self.assertEqual(out[0]['relative_body'],{})
        self.assertTrue(out[0]['relative_body_delayed'])
        self.assertEqual(h.diagnostics['nonempty_results'],1)
        w.result=Result(2,.03,0,[],None)
        self.assertEqual(h.update(im,.06),[])
        self.assertEqual(h.diagnostics['empty_results'],1)
    def test_partial_flow_retains_torso_and_valid_joint(self):
        w=Worker()
        def partial(a,b,p):
            # Test fixture: shoulder coordinates have y=80, nose y=120.
            return p+[2,0],(p[:,1]==80)|(p[:,1]==120)
        h=AsyncBody(w,flow=partial)
        im=np.zeros((480,640,3),np.uint8);d=Detector();d.poses=[pose(150)]
        rows=BodyLive(d).update(im,0)
        h.update(im,0);w.result=Result(1,0,0,rows,None)
        out=h.update(im,.03)
        self.assertEqual(out[0]['kind'],'flow')
        self.assertIn('shoulder_midpoint',out[0]['landmarks'])
        self.assertNotIn('left_ankle',out[0]['landmarks'])
        self.assertLess(out[0]['flow_fraction'],1.)
    def test_hand_flow_is_aligned_and_dropped_on_failure(self):
        w=Worker();h=AsyncBody(w,flow=flow);im=np.zeros((480,640,3),np.uint8)
        d=Detector();d.poses=[pose(150)]
        rows=BodyLive(d).update(im,0)
        wrist=rows[0]['landmarks']['left_wrist']
        rows[0]['hands']=[{'side':'left','body_id':rows[0]['id'],'points':{str(i):[wrist[0]+i,wrist[1]] for i in range(21)},'kind':'hand_neural'}]
        h.update(im,0);w.result=Result(1,0,0,rows,None)
        out=h.update(im,.03)
        self.assertEqual(out[0]['hands'][0]['kind'],'hand_flow')
        self.assertEqual(out[0]['hands'][0]['points']['0'][0],wrist[0]+2)
        h.flow=lambda a,b,p:(p,np.zeros(len(p),bool))
        out=h.update(im,.06)
        self.assertEqual(out[0]['hands'],[])
