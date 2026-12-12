import unittest
from hand_live import attach
from body_live import BodyLive
from test_body_live import pose,Detector
import numpy as np

class HandTests(unittest.TestCase):
    def test_wrist_association(self):
        rows=[{'id':1,'landmarks':{'left_wrist':[100,100],'left_elbow':[100,150],'right_wrist':[200,100],'right_elbow':[200,150]}}]
        hs=[{'points':{'0':[202,100]}},{'points':{'0':[101,100]}}]
        r=attach(rows,hs)
        self.assertEqual([(a['body_id'],a['side']) for a in r],[(1,'left'),(1,'right')])
        rows[0]['landmarks']['right_wrist']=[100,100]
        self.assertEqual(attach(rows,[hs[1]]),[])
    def test_confirmation(self):
        d=Detector();h=BodyLive(d,confirm_frames=2);im=np.zeros((480,640,3),np.uint8)
        d.poses=[pose(150)];self.assertEqual(h.update(im,0),[])
        a=h.update(im,.1);self.assertEqual(len(a),1)
        d.poses=[pose(150),pose(450)]
        b=h.update(im,.2);self.assertEqual([r['id'] for r in b],[a[0]['id']])
        d.poses=[pose(150)];self.assertEqual(len(h.update(im,.3)),1)
        d.poses=[pose(150),pose(450)];self.assertEqual(len(h.update(im,.4)),1)
        self.assertEqual(len(h.update(im,.45)),2)
    def test_duplicate_does_not_create_body(self):
        d=Detector();h=BodyLive(d,confirm_frames=2);im=np.zeros((480,640,3),np.uint8)
        d.poses=[pose(150)];h.update(im,0);a=h.update(im,.1)
        d.poses=[pose(150),pose(152)];self.assertEqual(h.update(im,.2),[])
        d.poses=[pose(150)];self.assertEqual(h.update(im,.3)[0]['id'],a[0]['id'])
