import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from head_motion import HeadMotion,LiveRates

def r(y):return Rotation.from_euler('y',y,degrees=True).as_matrix()
class MotionTests(unittest.TestCase):
    def test_stationary_and_prediction(self):
        h=HeadMotion()
        o=h.update(0.,r(0))
        self.assertAlmostEqual(o['filtered']['yaw_deg'],0)
        for i in range(1,20):o=h.update(i/30,r(i*2))
        self.assertLess(o['filtered']['yaw_deg'],o['raw']['yaw_deg'])
        self.assertGreater(o['predicted']['yaw_deg'],o['filtered']['yaw_deg'])
        self.assertLessEqual(o['predicted']['yaw_deg']-o['filtered']['yaw_deg'],8.001)
    def test_loss_and_jump(self):
        h=HeadMotion();a=h.update(0.,r(0))
        self.assertIsNone(h.update(.033,r(50)))
        b=h.update(.066,r(20))
        self.assertGreater(b['epoch'],a['epoch'])
        self.assertIsNone(h.update(.1,None))
        c=h.update(.13,r(30))
        self.assertAlmostEqual(c['filtered']['yaw_deg'],30)
        self.assertGreater(c['epoch'],b['epoch'])
        with self.assertRaises(ValueError):h.update(.13,r(1))
    def test_target_and_gap(self):
        h=HeadMotion();a=h.update(0,r(0));b=h.update(.033,r(40),new_target=True)
        self.assertGreater(b['epoch'],a['epoch'])
        self.assertAlmostEqual(b['predicted']['yaw_deg'],40)
        c=h.update(.3,r(5))
        self.assertAlmostEqual(c['filtered']['yaw_deg'],5)
    def test_rates(self):
        d=LiveRates()
        for i in range(31):o=d.update(i/30,8.,i%2==0)
        self.assertAlmostEqual(o['processed_fps'],30)
        self.assertEqual(o['samples'],31)
        self.assertAlmostEqual(o['availability'],16/31)

    def test_adaptive_stationary_and_motion(self):
        h=HeadMotion()
        for i in range(12):o=h.update(i/30,r(.2*(-1)**i))
        self.assertEqual(o['prediction_gain'],0.)
        self.assertAlmostEqual(o['adaptive']['yaw_deg'],o['filtered']['yaw_deg'])
        h=HeadMotion()
        for i in range(12):o=h.update(i/30,r(i*3))
        self.assertGreater(o['prediction_gain'],.9)
        self.assertGreater(o['adaptive']['yaw_deg'],o['filtered']['yaw_deg'])
