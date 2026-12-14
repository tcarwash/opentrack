import time,unittest
from stereo_capture import Frame,StereoCapture,pair_times,pair_skew
class PairClockTests(unittest.TestCase):
    def test_driver_pair_selects_capture_not_arrival(self):
        cap=StereoCapture(['/dev/video98','/dev/video99'])
        t=time.monotonic()-.08
        a=Frame(1,t+.045,None,t,1,'monotonic-soe')
        # Arrival closest is wrong; the earlier exposure is the good match.
        b=Frame(1,t+.026,None,t+.002,1,'monotonic-soe')
        c=Frame(2,t+.046,None,t+.04,2,'monotonic-soe')
        cap.queues[0].append(a);cap.queues[1].extend([b,c])
        self.assertEqual(cap.pair(timeout=0,clock='driver',prefer_close=True),(a,b))
        self.assertIsNone(cap.pair(timeout=0,clock='driver'))
    def test_invalid_clock_cannot_fuse(self):
        a=Frame(1,1.,None,.9,1,'monotonic-soe')
        b=Frame(1,1.,None,.9,1,'monotonic-other-source')
        self.assertIsNone(pair_times((a,b),'driver'))
        self.assertEqual(pair_skew((a,b),'driver'),float('inf'))
        self.assertEqual(pair_times((a,b),'arrival'),(1.,1.))
if __name__=='__main__':unittest.main()
