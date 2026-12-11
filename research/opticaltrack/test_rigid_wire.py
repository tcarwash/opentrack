import unittest,socket,json
import numpy as np
from rigid_tracking import RigidEstimate
from rigid_wire import encode,Receiver
from external_tracking import send_local

class WireTests(unittest.TestCase):
    def test_loopback_and_reject(self):
        ids=dict(session_id='s',calibration_id='a'*64,model_id='b'*64,object_id='fixture')
        e=RigidEstimate(np.array([1.,2.,3.]),np.eye(3),0.,('a','b'),.2)
        p=encode(e,**ids,sequence=0,clock_origin_s=10.,synthetic=True)
        with self.assertRaises(ValueError):Receiver(**ids).accept(p,10.03)
        r=Receiver(**ids,allow_synthetic=True)
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as a,socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as b:
            a.bind(('127.0.0.1',0));a.settimeout(1);send_local(b,a.getsockname()[1],p);packet,_=a.recvfrom(32768)
        d=r.accept(packet,10.03);self.assertEqual(d['quaternion_xyzw'],[0,0,0,1])
        with self.assertRaises(ValueError):r.accept(packet,10.04)
        with self.assertRaises(ValueError):Receiver(**ids,allow_synthetic=True).accept(packet,10.2)
        d['quaternion_xyzw']=[0,0,0,2]
        with self.assertRaises(ValueError):Receiver(**ids,allow_synthetic=True).accept(json.dumps(d).encode(),10.03)
