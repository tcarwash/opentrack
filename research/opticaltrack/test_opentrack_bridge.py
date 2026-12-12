import unittest,struct,socket
import numpy as np
from scipy.spatial.transform import Rotation
from opentrack_bridge import Bridge

def row(seq,t,angle=0,position=(0,0,650),epoch=1):
    r={'R':Rotation.from_euler('y',angle,degrees=True).as_matrix().tolist()}
    return {'status':'running','mode':'webcam','sequence':seq,'published_monotonic_s':t,
      'image_track':{'mode':'head','head_target_epoch':epoch},'cameras':[{'head_motion':{'raw':r,'filtered':r},'head_translation':{'raw':position,'filtered':position}}]}
class BridgeTests(unittest.TestCase):
    def test_packet(self):
        b=Bridge(distance_cm=65)
        self.assertEqual(struct.unpack('<6d',b.update(row(0,1),1)),(0,)*6)
        a=struct.unpack('<6d',b.update(row(1,1.03,20,(65,0,650)),1.03))
        self.assertAlmostEqual(a[0],6.5)
        self.assertAlmostEqual(abs(a[3]),20)
        self.assertIsNone(b.update(row(2,1.06,epoch=2),1.06))
        self.assertTrue(b.invalidated)
    def test_no_scale_stale_and_loss(self):
        b=Bridge()
        b.update(row(0,1),1)
        self.assertIsNone(b.update(row(1,1.03),1.4))
        a=struct.unpack('<6d',b.update(row(2,1.5,10,(80,0,650)),1.5))
        self.assertEqual(a[:3],(0,0,0))
        r=row(3,1.53);r['cameras'][0]['head_motion']=None
        self.assertIsNone(b.update(r,1.53))
    def test_loopback_bytes(self):
        b=Bridge()
        packet=b.update(row(0,1),1)
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as rx,socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as tx:
            rx.bind(('127.0.0.1',0));rx.settimeout(1)
            tx.sendto(packet,rx.getsockname())
            self.assertEqual(rx.recv(128),bytes(48))
