import unittest
import numpy as np
from kinematic_fit import calibrate,fit,SegmentPrior
from spatial import JointEstimate
from biomechanics import articulated_pose,Morphology

def e(p,strong=True):
    return JointEstimate(np.asarray(p,float),0.,'triangulated' if strong else 'depth',('a','b','c') if strong else ('a',))

class FitTests(unittest.TestCase):
    def test_calibration_asymmetry(self):
        body=Morphology(upper_arm=(.25,.34))
        frames=[{n:e(p) for n,p in articulated_pose(i/30,body).items()} for i in range(12)]
        r=calibrate(frames)
        self.assertAlmostEqual(r['left_shoulder','left_elbow'].length_m,.25)
        self.assertAlmostEqual(r['right_shoulder','right_elbow'].length_m,.34)
    def test_fit_weak_joint_and_preserve_strong_anchor(self):
        es={'left_elbow':e([0,0,0]),'left_wrist':e([.4,0,0],False),'head':None}
        r=fit(es,{('left_elbow','left_wrist'):SegmentPrior(.25,.018,12)})
        self.assertLess(abs(np.linalg.norm(r['left_elbow'].position_m-r['left_wrist'].position_m)-.25),.05)
        self.assertLess(np.linalg.norm(r['left_elbow'].position_m),.025)
        self.assertNotIn('head',r); self.assertEqual(r['left_wrist'].kind,'constrained')
        self.assertEqual(r['left_wrist'].original_kind,'depth')
        np.testing.assert_array_equal(es['left_wrist'].position_m,[.4,0,0])
    def test_bounded_correction(self):
        es={'left_elbow':e([0,0,0]),'left_wrist':e([1.,0,0],False)}
        r=fit(es,{('left_elbow','left_wrist'):SegmentPrior(.25,.018,12)},max_shift_m=.04)
        for n,p in r.items(): self.assertLessEqual(np.linalg.norm(p.position_m-es[n].position_m),.040000001)
    def test_weak_calibration_rejected(self):
        self.assertEqual(calibrate([{'head':e([0,1,0],False),'neck':e([0,.8,0])}]*12),{})
