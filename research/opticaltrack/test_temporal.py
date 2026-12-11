import unittest
import numpy as np
from spatial import JointEstimate
from temporal import TemporalTracker


def est(x):
    return {'wrist':JointEstimate(np.array([x,0.,0.]),0.,'depth',('a',))}


class TemporalTests(unittest.TestCase):
    def test_cold_start_confirmation(self):
        t=TemporalTracker()
        self.assertIsNone(t.update(0.,est(5.))['wrist'])
        self.assertIsNone(t.update(.033,est(0.))['wrist'])
        self.assertEqual(t.update(.066,est(.01))['wrist'].kind,'observation')
    def test_outlier_does_not_poison_velocity(self):
        t=TemporalTracker()
        t.update(0.,est(0.)); t.update(.033,est(.01))
        o=t.update(.066,est(1.))['wrist']
        self.assertEqual(o.kind,'prediction')
        self.assertAlmostEqual(o.position_m[0],.02)
        self.assertAlmostEqual(o.last_observation_s,.033)
        self.assertEqual(t.update(.099,est(.03))['wrist'].kind,'observation')
    def test_prediction_expires(self):
        t=TemporalTracker()
        t.update(0.,est(0.)); t.update(.033,est(.01))
        self.assertEqual(t.update(.10,{})['wrist'].kind,'prediction')
        self.assertIsNone(t.update(.14,{})['wrist'])
        self.assertIsNone(t.update(.30,est(0.))['wrist'])
    def test_reacquisition(self):
        t=TemporalTracker()
        t.update(0.,est(0.)); t.update(.033,est(.01))
        self.assertEqual(t.update(.066,est(1.))['wrist'].kind,'prediction')
        self.assertEqual(t.update(.099,est(1.01))['wrist'].kind,'observation')
    def test_invalid_frame_is_atomic(self):
        t=TemporalTracker(); t.update(0.,est(0.))
        with self.assertRaises(ValueError): t.update(.03,est(np.nan))
        self.assertEqual(t.update(.03,est(.01))['wrist'].kind,'observation')
        with self.assertRaises(ValueError): t.update(.02,est(.01))
