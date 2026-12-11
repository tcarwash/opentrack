import tempfile,unittest
from pathlib import Path
import numpy as np
from calibration import Calibration,CalibratedCamera
from synchronization import ClockMap,fit_clock,Matcher,TimedFrame
from simulate import rig

class CalibrationSyncTests(unittest.TestCase):
    def test_rig_roundtrip(self):
        a=Calibration([CalibratedCamera(c,640,480) for c in rig(3)])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'rig.json'; a.save(path); b=Calibration.load(path)
            self.assertEqual(a.id,b.id)
            self.assertEqual(a.id,Calibration(reversed(a.cameras)).id)
            np.testing.assert_allclose(b.cameras[0].camera.projection,a.cameras[0].camera.projection)
    def test_clock_fit(self):
        t=np.arange(10,dtype=float)
        c=fit_clock(t,1.00002*t+.025)
        self.assertAlmostEqual(c.convert(8),8.02516)
        with self.assertRaises(ValueError): fit_clock(t, t+np.r_[np.zeros(9),.1])
    def test_no_reuse_and_group_skew(self):
        m=Matcher(['a','b','c'])
        for cid,ts in [('a',1.),('b',.992),('c',1.008)]:
            m.push(TimedFrame(cid,1,ts,None))
        _,g=m.match('a')
        self.assertEqual([f.camera_id for f in g],['a','b'])
        m.push(TimedFrame('a',2,1.033,None))
        _,g=m.match('a'); self.assertEqual(len(g),1)
    def test_uncertainty_rejects(self):
        m=Matcher(['a','b'])
        m.push(TimedFrame('a',0,1.,None,.004))
        m.push(TimedFrame('b',0,1.006,None,.004))
        self.assertEqual(len(m.match('a')[1]),1)
        with self.assertRaises(ValueError): m.push(TimedFrame('a',0,2.,None))
