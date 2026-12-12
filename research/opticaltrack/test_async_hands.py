import unittest
import numpy as np
from async_hands import AsyncHands
from async_inference import Result
class Worker:
    def __init__(self):self.seq=0;self.result=None;self.stats={}
    def submit(self,rgb,t,*,context):self.seq+=1;return self.seq
    def poll(self,**kw):return self.result if self.result and self.result.sequence>kw['after_sequence'] else None
def hand():return {'points':{str(i):[100+i,100] for i in range(21)},'confidence':.99,'kind':'hand_neural'}
class Tests(unittest.TestCase):
    def test_independent_and_delayed(self):
        w=Worker();h=AsyncHands(w,flow=lambda a,b,p:(p,np.zeros(len(p),bool)))
        im=np.zeros((240,320,3),np.uint8)
        h.update(im,0,[])
        w.result=Result(1,0,0,{'hands':[hand()],'diagnostics':{'palms':1}},None)
        r=h.update(im,.05,[])
        self.assertEqual(r['current'],[]);self.assertEqual(len(r['delayed']),1)
        self.assertEqual(r['diagnostics']['state'],'detected')
        w.result=Result(2,.05,0,{'hands':[],'diagnostics':{}},None)
        self.assertEqual(h.update(im,.1,[])['delayed'],[])
    def test_checked_flow_unattached_and_attached(self):
        w=Worker();h=AsyncHands(w,flow=lambda a,b,p:(p+[1,0],np.ones(len(p),bool)))
        im=np.zeros((240,320,3),np.uint8);h.update(im,0,[])
        w.result=Result(1,0,0,{'hands':[hand()],'diagnostics':{}},None)
        r=h.update(im,.05,[])
        self.assertEqual(r['current'][0]['kind'],'hand_flow')
        self.assertNotIn('body_id',r['current'][0])
        r=h.update(im,.1,[{'id':3,'landmarks':{'left_wrist':[102,100]}}])
        self.assertEqual(r['current'][0]['body_id'],3)
        self.assertEqual(r['current'][0]['points']['0'],[102,100])
    def test_real_worker_context(self):
        import time
        from async_inference import LatestInference
        class Detector:
            def infer(self,rgb,context):
                return {'hands':[hand()],'diagnostics':{'wrist_slots':len(context)}}
        with LatestInference(Detector) as worker:
            worker.submit(np.zeros((240,320,3),np.uint8),0.,context=[])
            result=None
            for _ in range(100):
                result=worker.poll(now_capture_s=.1,max_age_s=.2)
                if result is not None:break
                time.sleep(.01)
            self.assertIsNotNone(result)
            self.assertIsNone(result.error)
            self.assertEqual(result.value['diagnostics']['wrist_slots'],0)
