import unittest
from collections import deque
import numpy as np
from skeleton_prior import BoneGate,AdaptiveHorizon
from spatial import JointEstimate
from temporal import TemporalTracker

def e(x,strong=True):
    return JointEstimate(np.array([x,0.,0.]),0.,'triangulated' if strong else 'depth',('a','b','c') if strong else ('a',))

class PriorTests(unittest.TestCase):
    def test_learn_and_reject_weak_joint(self):
        g=BoneGate(min_samples=3)
        for _ in range(3): g.update({'left_elbow':e(0),'left_wrist':e(.25)})
        self.assertIsNone(g.update({'left_elbow':e(0),'left_wrist':e(.8,False)})['left_wrist'])
        self.assertIsNotNone(g.update({'left_elbow':e(0),'left_wrist':e(.26,False)})['left_wrist'])
    def test_no_blame_two_weak(self):
        g=BoneGate(3)
        for _ in range(3): g.update({'left_elbow':e(0),'left_wrist':e(.25)})
        self.assertIsNotNone(g.update({'left_elbow':e(0,False),'left_wrist':e(.8,False)})['left_wrist'])
    def test_adaptive_cap(self):
        p=AdaptiveHorizon()
        stable=deque([(0,np.zeros(3)),(.033,np.zeros(3)),(.066,np.zeros(3))])
        moving=deque([(0,np.zeros(3)),(.033,np.ones(3)*.03),(.066,np.zeros(3))])
        self.assertLess(p(moving),p(stable))
        self.assertLessEqual(p(stable),.1)
    def test_adaptive_prediction_expires(self):
        t=TemporalTracker(horizon_policy=AdaptiveHorizon())
        t.update(0,{'head':e(0)}); t.update(.033,{'head':e(.01)})
        self.assertIsNone(t.update(.09,{})['head'])
