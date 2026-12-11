import json,socket,unittest
import numpy as np
from external_tracking import encode,ShadowReceiver,send_local
from pipeline import PipelineFrame
from spatial import JointEstimate

class ExternalTests(unittest.TestCase):
    def setUp(self):
        self.cal='a'*64
        self.frame=PipelineFrame(0.,('a','b'),{
            'wrist':JointEstimate(np.array([0.,1.,0.]),0.,'triangulated',('a','b')),
            'depth':JointEstimate(np.ones(3),0.,'depth',('a',)),
            'missing':None},{})
    def packet(self,**kwargs):
        return encode(self.frame,session_id='test',calibration_id=self.cal,sequence=1,
                      clock_origin_s=10.,**kwargs)
    def test_local_roundtrip(self):
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as rx, socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as tx:
            rx.bind(('127.0.0.1',0)); rx.settimeout(1.)
            send_local(tx,rx.getsockname()[1],self.packet())
            packet,_=rx.recvfrom(32769)
        r=ShadowReceiver('test',self.cal)
        d=r.accept(packet,10.03)
        self.assertEqual(list(d['joints']),['wrist'])
        with self.assertRaises(ValueError): r.accept(packet,10.04)
    def test_reject_synthetic_stale_and_future(self):
        r=ShadowReceiver('test',self.cal)
        with self.assertRaises(ValueError): r.accept(self.packet(synthetic=True),10.03)
        with self.assertRaises(ValueError): r.accept(self.packet(),10.2)
        with self.assertRaises(ValueError): r.accept(self.packet(),9.99)
        self.assertEqual(r.last_sequence,-1)
    def test_reject_bad_calibration_and_nan(self):
        r=ShadowReceiver('test',self.cal)
        d=json.loads(self.packet()); d['calibration_id']='b'*64
        with self.assertRaises(ValueError): r.accept(json.dumps(d).encode(),10.03)
        d=json.loads(self.packet()); d['joints']['wrist']['position_m'][0]=float('nan')
        with self.assertRaises(ValueError): r.accept(json.dumps(d).encode(),10.03)
