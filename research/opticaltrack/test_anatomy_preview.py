import unittest
from types import SimpleNamespace
import numpy as np
from anatomy_session import AnatomySession
from spatial import JointEstimate
from biomechanics import articulated_pose
from relative_preview import RelativeDetector,relative_points
from hybrid_pose import ImageTrack

class AnatomyPreviewTests(unittest.TestCase):
    def test_frozen_calibration_then_overlay(self):
        session=AnatomySession(8)
        es={n:JointEstimate(p,0.,'triangulated',('a','b','c')) for n,p in articulated_pose(0).items()}
        for _ in range(8):
            out,info=session.update(es);self.assertFalse(out)
        self.assertEqual(info['state'],'ready')
        out,info=session.update(es)
        self.assertTrue(out);self.assertTrue(all(x['kind']=='constrained' for x in out.values()))
        self.assertTrue(all(e.kind=='triangulated' for e in es.values()))
        self.assertFalse(session.update({})[0])
    def test_relative_only_current_detection(self):
        body=np.random.default_rng(1).normal(0,.2,(33,3))
        pose=SimpleNamespace(relative_body=body)
        valid=np.ones(33,bool);pixels=np.zeros((33,2))
        d=relative_points(pose,ImageTrack(pixels,valid,'detector',0.,0.,'corroborated'))
        self.assertTrue(d);self.assertEqual(d['hip_midpoint']['kind'],'inferred')
        np.testing.assert_allclose(d['hip_midpoint']['p'],[0,0,0],atol=1e-12)
        self.assertFalse(relative_points(pose,ImageTrack(pixels,valid,'flow',.03,.03,'propagated')))
        self.assertFalse(relative_points(None,ImageTrack(pixels,valid,'detector',0.,0.,'corroborated')))
