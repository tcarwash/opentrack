import unittest
import numpy as np
from occlusion import circle_projection,refine_predictions
from kinematic_fit import SegmentPrior
from temporal import TrackOutput
from spatial import JointEstimate

class OcclusionTests(unittest.TestCase):
    def test_circle_geometry(self):
        p=circle_projection(np.array([.3,.4,.2]),np.zeros(3),np.array([.6,0,0]),.5,.5)
        self.assertAlmostEqual(np.linalg.norm(p),.5)
        self.assertAlmostEqual(np.linalg.norm(p-[.6,0,0]),.5)
        self.assertIsNone(circle_projection(np.ones(3),np.zeros(3),np.array([2.,0,0]),.5,.5))
        self.assertIsNone(circle_projection(np.array([.3,0,0]),np.zeros(3),np.array([.6,0,0]),.5,.5))
    def test_prediction_provenance_and_age(self):
        a=np.array([0.,0,0]); p=np.array([.32,0,0])
        tracked={'elbow':TrackOutput(a,1.,'observation',1.,'triangulated'),
                 'wrist':TrackOutput(p,1.,'prediction',.95,'temporal')}
        raw={'elbow':JointEstimate(a,1.,'triangulated',('a','b'))}
        priors={('elbow','wrist'):SegmentPrior(.25,.02,12)}
        out=refine_predictions(tracked,raw,priors)
        self.assertEqual(out['wrist'].kind,'constrained_prediction')
        self.assertEqual(out['wrist'].last_observation_s,.95)
        self.assertLess(abs(np.linalg.norm(out['wrist'].position_m)-.25),.02)
        self.assertEqual(refine_predictions(tracked,raw,priors,max_age=.01),{})
        self.assertEqual(refine_predictions(tracked,raw,priors,max_shift=.01),{})
        self.assertEqual(refine_predictions(tracked,{},priors),{})
        np.testing.assert_array_equal(tracked['wrist'].position_m,p)
