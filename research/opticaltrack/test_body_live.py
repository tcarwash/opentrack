import unittest
import numpy as np
from zoo_pose import PoseObservation
from body_live import BodyLive,convert,flatten
def pose(x):
    p=np.zeros((33,4));p[:,:2]=[x,120];p[:,2:]=1
    p[11,:2]=[x-20,80];p[12,:2]=[x+20,80];p[23,:2]=[x-15,160];p[24,:2]=[x+15,160]
    p[27,:2]=[x-15,240];p[28,:2]=[x+15,240]
    return PoseObservation(p,np.zeros((33,3)),.9)
class Detector:
    poses=[]
    def infer(self,rgb):return self.poses
class BodyTests(unittest.TestCase):
    def test_two_bodies_and_order(self):
        d=Detector();h=BodyLive(d);im=np.zeros((480,640,3),np.uint8)
        d.poses=[pose(150),pose(450)];a=h.update(im,0)
        self.assertEqual(len(a),2)
        d.poses=[pose(445),pose(155)];b=h.update(im,.03)
        self.assertEqual([r['id'] for r in b],[a[1]['id'],a[0]['id']])
        points,edges=flatten(b);self.assertIn('body1:left_shoulder',points)
        self.assertTrue(all(a.split(':')[0]==b.split(':')[0] for a,b in edges))
        d.poses=[];self.assertEqual(h.update(im,.06),[])
        d.poses=[pose(150)];self.assertGreater(h.update(im,.7)[0]['id'],2)
    def test_outside_and_missing_torso(self):
        p=pose(150);p.pixels[27,0]=-1
        self.assertNotIn('left_ankle',convert(p,640,480).points)
        p.pixels[[11,12,23,24],2:]=0
        self.assertIsNone(convert(p,640,480))
    def test_partial_and_tiles(self):
        from body_live import TiledBodyDetector
        p=pose(150);p.pixels[[23,24],2:]=0
        d=convert(p,640,480)
        self.assertIn('shoulder_midpoint',d.relative)
        self.assertNotIn('hip_midpoint',d.relative)
        class LocalDetector:
            def infer(self,rgb):
                if rgb.shape[1]>400:return []
                return [pose(150)]
        im=np.zeros((480,640,3),np.uint8)
        r=TiledBodyDetector(LocalDetector()).infer(im)
        self.assertEqual(len(r),2)
        self.assertGreater(r[1].pixels[0,0]-r[0].pixels[0,0],200)
