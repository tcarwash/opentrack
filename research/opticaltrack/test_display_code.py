import unittest,importlib.util
import numpy as np
from display_code import pattern,decode

@unittest.skipUnless(importlib.util.find_spec('cv2'),'OpenCV optional')
class DisplayTests(unittest.TestCase):
    def im(self,a):
        return np.repeat(np.repeat(a*255,20,axis=0),20,axis=1).repeat(3).reshape(120,160,3)
    def test_perspective_and_corruption(self):
        import cv2
        p=np.array([[25,30],[195,15],[208,155],[12,164]],np.float32)
        src=np.array([[0,0],[159,0],[159,119],[0,119]],np.float32)
        H=cv2.getPerspectiveTransform(src,p)
        for seq in (0,1,257,49152,65535):
            a=pattern(seq);im=cv2.warpPerspective(self.im(a),H,(230,180))
            self.assertEqual(decode(im,p),seq)
            a[2,3]^=1
            self.assertIsNone(decode(cv2.warpPerspective(self.im(a),H,(230,180)),p))
    def test_ambiguous(self):
        p=np.array([[0,0],[159,0],[159,119],[0,119]],np.float32)
        a=self.im(pattern(3));a[40:60,40:60]=128
        self.assertIsNone(decode(a,p))
        self.assertIsNone(decode(np.zeros_like(a),p))
