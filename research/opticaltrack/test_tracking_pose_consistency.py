"""Synthetic confidence gates for the two-view rigid-pose research candidate."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from tracking_pose_consistency import (
    kabsch,verified_stereo_points,stereo_rigid_candidate,check_pose)
from tracking_silhouette_pose_experiment import rig,project


class GeometricConsistencyTests(unittest.TestCase):
    def setUp(self):
        self.cal=rig()
        self.rng=np.random.default_rng(64)
        self.xyz=self.rng.uniform([-.12,-.08,-.02],[.12,.08,.02],(46,3))
        self.r=Rotation.from_euler('xyz',[9,-22,11],degrees=True).as_matrix()
        self.t=np.array([.08,.006,-.91])
        self.world=self.xyz@self.r.T+self.t
        self.uv=[project(c,self.world)[0] for c in self.cal.cameras]
    def test_recovered_candidate_and_reject_wrong_orientation(self):
        rows=[(np.arange(len(self.xyz)),u) for u in self.uv]
        x,y=verified_stereo_points(self.cal,self.xyz,rows)
        self.assertEqual(len(x),len(self.xyz))
        pose=stereo_rigid_candidate(x,y)
        self.assertIsNotNone(pose)
        r,t,keep=pose
        self.assertEqual(int(keep.sum()),len(x))
        self.assertLess(np.linalg.norm(t-self.t),.0005)
        self.assertLess(Rotation.from_matrix(r@self.r.T).magnitude(),.001)
        self.assertTrue(check_pose(r,t,x,y)['accepted'])
        wrong=Rotation.from_euler('xyz',[9,-60,11],degrees=True).as_matrix()
        self.assertFalse(check_pose(wrong,t,x,y)['accepted'])
    def test_recover_outliers_and_refuse_corrupt_geometry(self):
        rows=[(np.arange(len(self.xyz)),u.copy()) for u in self.uv]
        # Grossly wrong matches in one view must be rejected by two-view
        # epipolar/reprojection support before forming 3D correspondences.
        rows[1][1][:8]+=[80,35]
        x,y=verified_stereo_points(self.cal,self.xyz,rows)
        self.assertLess(len(x),len(self.xyz))
        self.assertGreaterEqual(len(x),30)
        self.assertIsNotNone(stereo_rigid_candidate(x,y))
        # A different translation for half the correspondences must not
        # validate one rigid object map.
        altered=np.vstack([self.world[:23],self.world[23:]+[.1,-.07,.04]])
        self.assertIsNone(stereo_rigid_candidate(self.xyz,altered))
    def test_underdetermined_refused(self):
        self.assertIsNone(stereo_rigid_candidate(self.xyz[:7],self.world[:7]))
        self.assertIsNone(check_pose(np.eye(3),self.t,self.xyz[:7],self.world[:7]))
        with self.assertRaises(ValueError):
            kabsch(self.xyz[:2],self.world[:2])

if __name__=='__main__':unittest.main()
