import unittest
from types import SimpleNamespace
import numpy as np
from async_pose import AsyncPose
from async_inference import Result

class FakeWorker:
    def __init__(self):
        self.seq=0; self.result=None
    def submit(self,rgb,t):
        self.seq+=1; return self.seq
    def poll(self,*,after_sequence,now_capture_s,max_age_s):
        return self.result if self.result and self.result.sequence>after_sequence else None
    def publish(self,seq,t,x=20):
        self.result=Result(seq,t,0,[SimpleNamespace(pixels=np.tile([x,20,.9,.9],(33,1)))],None)

def shift(a,b,p):
    return p+[int(b[0,0,0])-int(a[0,0,0]),0],np.ones(len(p),bool)

class AsyncPoseTests(unittest.TestCase):
    def im(self,i):
        return np.full((100,100,3),i,np.uint8)
    def test_delayed_confirmation_and_catchup(self):
        w=FakeWorker(); tr=AsyncPose(w,flow=shift)
        tr.update(self.im(0),0.)
        w.publish(1,0.)
        self.assertEqual(tr.update(self.im(1),.033).kind,'unavailable')
        w.publish(2,.033,21)
        o=tr.update(self.im(2),.066)
        self.assertEqual(o.reason,'corroborated_result')
        self.assertEqual(o.kind,'flow')
        np.testing.assert_array_equal(o.pixels[:,0],22)
        self.assertAlmostEqual(o.detector_age_s,.033)
    def test_missing_source_and_gap(self):
        w=FakeWorker(); tr=AsyncPose(w,max_frames=2,flow=shift)
        tr.update(self.im(0),0.); tr.update(self.im(1),.033)
        w.publish(1,0.)
        o=tr.update(self.im(2),.066)
        self.assertEqual(o.kind,'unavailable'); self.assertEqual(tr.rejected_results,1)
        w.publish(3,.066)
        self.assertEqual(tr.update(self.im(3),.2).kind,'unavailable')
        self.assertEqual(tr.rejected_results,2)
    def test_disagreement_needs_reconfirmation(self):
        w=FakeWorker(); tr=AsyncPose(w,flow=shift)
        tr.update(self.im(0),0.); w.publish(1,0.)
        tr.update(self.im(1),.033); w.publish(2,.033,21)
        tr.update(self.im(2),.066); w.publish(3,.066,70)
        self.assertEqual(tr.update(self.im(3),.099).kind,'unavailable')
    def test_age_expires(self):
        w=FakeWorker(); tr=AsyncPose(w,flow=shift,max_age_s=.07)
        tr.update(self.im(0),0.); w.publish(1,0.)
        tr.update(self.im(1),.033); w.publish(2,.033,21)
        tr.update(self.im(2),.066); tr.update(self.im(3),.099)
        self.assertEqual(tr.update(self.im(4),.132).kind,'unavailable')
