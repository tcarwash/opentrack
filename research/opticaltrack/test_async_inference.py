import unittest
from threading import Event
import time
import numpy as np
from async_inference import LatestInference

class AsyncTests(unittest.TestCase):
    def test_mailbox_and_frame_ownership(self):
        start=Event(); release=Event(); finished=Event(); seen=[]
        class D:
            def infer(self,a):
                seen.append(int(a[0,0,0]))
                if len(seen)==1: start.set(); release.wait(2)
                if len(seen)==2: finished.set()
                return seen[-1]
        im=np.zeros((8,8,3),np.uint8)
        with LatestInference(D) as w:
            w.submit(im,0.); self.assertTrue(start.wait(2))
            im[:]=1; w.submit(im,.03)
            im[:]=2; w.submit(im,.06); im[:]=9
            release.set(); self.assertTrue(finished.wait(2))
            deadline=time.monotonic()+2
            result=None
            while time.monotonic()<deadline:
                result=w.poll(after_sequence=1,now_capture_s=.09)
                if result is not None: break
                time.sleep(.001)
            self.assertIsNotNone(result)
            self.assertEqual(result.sequence,3); self.assertEqual(result.value,2)
            self.assertAlmostEqual(result.capture_s,.06)
            self.assertEqual(w.stats['replaced'],1)
            self.assertIsNone(w.poll(now_capture_s=.5))
            self.assertIsNone(w.poll(now_capture_s=.01))
            self.assertIsNone(w.poll(after_sequence=3,now_capture_s=.09))
    def test_inference_error(self):
        class D:
            def infer(self,a): raise ValueError('bad frame')
        with LatestInference(D) as w:
            w.submit(np.zeros((8,8,3),np.uint8),0.)
            deadline=time.monotonic()+2
            while time.monotonic()<deadline:
                result=w.poll(now_capture_s=0.)
                if result is not None: break
                time.sleep(.001)
            self.assertIn('bad frame',result.error)
            with self.assertRaises(ValueError):
                w.submit(np.zeros((8,8,3),np.uint8),0.)
    def test_closed(self):
        w=LatestInference(lambda:None); w.close()
        with self.assertRaises(RuntimeError):
            w.submit(np.zeros((8,8,3),np.uint8),0.)
