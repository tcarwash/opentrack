import unittest
import numpy as np
from biomechanics import Morphology,articulated_pose,included_angle,minimum_jerk_progress

class BiomechanicsTests(unittest.TestCase):
    def test_lengths_invariant_and_asymmetric(self):
        b=Morphology(upper_arm=(.28,.33),thigh=(.42,.46))
        for family in ('reach','step','squat'):
            for t in np.linspace(0,3,30):
                p=articulated_pose(t,b,family)
                self.assertEqual(len(p),17)
                for i,side in enumerate(('left','right')):
                    for a,c,length in [('shoulder','elbow',b.upper_arm),('elbow','wrist',b.forearm),('hip','knee',b.thigh),('knee','ankle',b.shank),('ankle','toe',b.foot)]:
                        self.assertAlmostEqual(np.linalg.norm(p[f'{side}_{a}']-p[f'{side}_{c}']),length[i])
    def test_minimum_jerk(self):
        self.assertEqual(minimum_jerk_progress(0),0)
        self.assertEqual(minimum_jerk_progress(1),1)
        self.assertAlmostEqual(minimum_jerk_progress(.5),.5)
        self.assertTrue(np.all(np.diff(minimum_jerk_progress(np.linspace(0,1,100)))>=0))
    def test_angle_not_twist(self):
        self.assertAlmostEqual(included_angle(np.array([1,0,0]),np.zeros(3),np.array([0,1,0])),np.pi/2)
        self.assertIsNone(included_angle(np.zeros(3),np.zeros(3),np.ones(3)))
