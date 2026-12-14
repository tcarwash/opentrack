import unittest
import numpy as np
import cv2
from stereo_timing import STATES,brackets,analyze
from stereo_timing_capture import detector,read_id

def samples(period,phase,delay,variable=False):
    edges=np.r_[0,np.cumsum([.44+(i*137%240)*.001 for i in range(1,STATES)])]
    ts=np.arange(phase,edges[-1]+.6,period)
    return [(float(t+delay+(0.16 if variable and t>edges[-1]/2 else 0)),
             int(np.clip(np.searchsorted(edges,t,side='right')-1,0,STATES-1))) for t in ts]

class TimingTests(unittest.TestCase):
    def test_known_delay(self):
        result=analyze(samples(1/15,.01,0),samples(1/8,.02,.047))
        self.assertTrue(result['accepted'],result)
        self.assertLess(abs(result['estimate_ms']-47),20)
        self.assertLessEqual(result['consensus_interval_ms'][0],47)
        self.assertGreaterEqual(result['consensus_interval_ms'][1],47)
        self.assertFalse(result['exposure_sync_verified'])
    def test_variable_delay(self):
        self.assertFalse(analyze(samples(1/15,.01,0),samples(1/8,.02,.047,True))['accepted'])
    def test_skips(self):
        self.assertEqual(brackets([(0,0),(.1,0),(.2,None),(.3,1),(.4,3)]),{1:(.1,.3)})
        with self.assertRaises(ValueError):brackets([(0,2),(.1,1)])
        self.assertFalse(analyze([(0,0),(.1,1)],[(0,0),(.1,1)])['accepted'])
    def test_optical_ids(self):
        dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
        d=detector()
        for i in range(STATES):
            cells=cv2.aruco.generateImageMarker(dictionary,i,6)
            marker=cv2.resize(cells,(96,96),interpolation=cv2.INTER_NEAREST)
            im=np.full((480,640),255,np.uint8);im[160:256,270:366]=marker
            k,_=read_id(d,cv2.cvtColor(im,cv2.COLOR_GRAY2BGR))
            self.assertEqual(k,i)
if __name__=='__main__':unittest.main()
