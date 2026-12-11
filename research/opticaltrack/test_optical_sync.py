import unittest
import numpy as np
from optical_sync import OpticalClock,Transition,transition_brackets,match_schedule

class SyncTests(unittest.TestCase):
    def test_true_time_in_interval(self):
        t=np.linspace(2,12,20);scale=1.0002;offset=.037
        c=OpticalClock([Transition(x-.005,x+.006,scale*x+offset-.001,scale*x+offset+.001) for x in t])
        for x in t:
            lo,hi=c.interval(x);self.assertLessEqual(lo,scale*x+offset+1e-9);self.assertGreaterEqual(hi,scale*x+offset-1e-9)
        with self.assertRaises(ValueError):c.interval(20)
    def test_mixed_samples_and_missing(self):
        e=transition_brackets([0,.01,.02,.03],[0,.5,1,1],exposure_half_s=.001)
        self.assertEqual(e,[(-.001,.021,1)])
        with self.assertRaises(ValueError):match_schedule(e,[])
    def test_inconsistent(self):
        with self.assertRaises(ValueError):OpticalClock([Transition(i,i+.001,i+(1 if i==4 else 0),i+.001+(1 if i==4 else 0)) for i in range(6)])
