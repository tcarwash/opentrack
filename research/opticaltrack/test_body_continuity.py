import unittest
import numpy as np
from body_continuity import torso_cost,ArmConsistency
from body_live import convert,BodyLive
from test_body_live import pose,Detector

class ContinuityTests(unittest.TestCase):
    def test_overhead_arms_keep_track(self):
        p=pose(200);q=pose(200)
        for i in (13,14,15,16,17,18,19,20,21,22):q.pixels[i,:2]=[200+(i%2)*40,10+(i%3)*12]
        self.assertEqual(torso_cost(convert(p,640,480),convert(q,640,480)),0)
        d=Detector();h=BodyLive(d);im=np.zeros((480,640,3),np.uint8)
        d.poses=[p,pose(450)];a=h.update(im,0)
        d.poses=[pose(450),q];b=h.update(im,.1)
        self.assertEqual([r['id'] for r in b],[a[1]['id'],a[0]['id']])
    def test_arms_can_rotate_without_length_rejection(self):
        h=ArmConsistency()
        for a in np.linspace(0,np.pi,20):
            u=np.array([np.sin(a),-np.cos(a),0])
            r={'left_shoulder':{'p':[0,0,0]},'left_elbow':{'p':(.28*u).tolist()},'left_wrist':{'p':(.53*u).tolist()}}
            self.assertEqual(h.check(r),set())
        r['left_wrist']={'p':[.9,.9,0]}
        self.assertIn('left_wrist',h.check(r))
    def test_fresh_crop_recovery(self):
        class CropDetector:
            step=0
            def infer(self,rgb):
                if rgb.shape[1]==640:
                    self.step+=1
                    return [pose(300)] if self.step==1 else []
                # The crop is centered at 300; local coordinates must be restored.
                return [pose(rgb.shape[1]/2)]
        d=CropDetector();h=BodyLive(d);im=np.zeros((480,640,3),np.uint8)
        a=h.update(im,0);b=h.update(im,.1)
        self.assertEqual(len(a),1);self.assertEqual(len(b),1)
        self.assertEqual(a[0]['id'],b[0]['id'])
        self.assertEqual(b[0]['kind'],'detector_recovery')
        self.assertEqual(h.recovery_accepted,1)
        self.assertEqual(h.update(im,.7),[])
