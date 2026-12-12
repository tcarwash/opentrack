import unittest
from types import SimpleNamespace
import numpy as np
from camera_focus import FocusLock,SharpnessMonitor

class Camera:
    def __init__(self):self.auto=1;self.focus=0
    def run(self,args,**kwargs):
        c=args[-1]
        if c=='--list-ctrls':s='focus_absolute (int): min=0 max=40 step=1\nfocus_automatic_continuous (bool): value=1'
        elif c.startswith('--get-ctrl'):s=f'focus_automatic_continuous: {self.auto}\nfocus_absolute: {self.focus}'
        else:
            key,v=c.split('=',1)[1].split('=')
            if key=='focus_absolute':self.focus=int(v)
            else:self.auto=int(v)
            s=''
        return SimpleNamespace(stdout=s)
class FocusTests(unittest.TestCase):
    def test_lock_restore(self):
        c=Camera();f=FocusLock('/dev/video0',12,run=c.run)
        f.start();self.assertEqual((c.auto,c.focus),(0,12))
        f.close();self.assertEqual(c.auto,1)
        c.auto=0;c.focus=8
        f.start();f.close();self.assertEqual((c.auto,c.focus),(0,8))
    def test_invalid(self):
        c=Camera();f=FocusLock('/dev/video0',41,run=c.run)
        with self.assertRaises(ValueError):f.start()
        self.assertEqual(c.auto,1)
    def test_blur(self):
        import cv2
        rng=np.random.default_rng(15)
        im=rng.integers(0,256,(480,640,3),dtype=np.uint8)
        q=SharpnessMonitor()
        for _ in range(20):q.update(im)
        b=q.update(cv2.GaussianBlur(im,(21,21),5))
        self.assertTrue(b['sharpness_drop'])
