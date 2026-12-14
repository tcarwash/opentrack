import unittest
import numpy as np
from geometry import Observation, triangulate


def obs(i, center, point, *, noise=(0, 0), t=1., confidence=1.):
    k = np.array([[800., 0, 320], [0, 800., 240], [0, 0, 1.]])
    p = k @ np.column_stack((np.eye(3), -np.asarray(center)))
    q = p @ np.append(point, 1.)
    return Observation(str(i), p, tuple(q[:2] / q[2] + noise), t, confidence)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([.2, .3, 3.])
        self.centers = [(-.6, 0, 0), (.6, 0, 0), (0, .5, 0), (0, -.5, 0)]

    def test_exact_two_view(self):
        est = triangulate([obs(i, c, self.x) for i, c in enumerate(self.centers[:2])])
        np.testing.assert_allclose(est.position_m, self.x, atol=1e-9)

    def test_noisy_four_view(self):
        est = triangulate([obs(i, c, self.x, noise=(i*.3, -i*.2)) for i, c in enumerate(self.centers)])
        self.assertLess(np.linalg.norm(est.position_m-self.x), .015)
        self.assertLess(est.rms_px, 2.)

    def test_bad_camera(self):
        est = triangulate([obs(i, c, self.x, noise=(150, 90) if i == 3 else (0, 0)) for i, c in enumerate(self.centers)])
        self.assertEqual(set(est.camera_ids), {'0', '1', '2'})
        np.testing.assert_allclose(est.position_m, self.x, atol=1e-9)

    def test_skew(self):
        self.assertIsNone(triangulate([obs(i, c, self.x, t=1.+.05*i) for i,c in enumerate(self.centers[:2])]))

    def test_small_baseline(self):
        self.assertIsNone(triangulate([obs(0, (0,0,0), self.x), obs(1, (.001,0,0), self.x)]))

    def test_behind_camera(self):
        self.assertIsNone(triangulate([obs(i,c,[.2,.3,-3.]) for i,c in enumerate(self.centers[:2])]))

    def test_single_or_low_confidence(self):
        a = obs(0,self.centers[0],self.x)
        self.assertIsNone(triangulate([a]))
        self.assertIsNone(triangulate([a,obs(1,self.centers[1],self.x,confidence=.1)]))

    def test_duplicate(self):
        a = obs(0,self.centers[0],self.x)
        with self.assertRaises(ValueError): triangulate([a,a])

    def test_three_way_disagreement(self):
        self.assertIsNone(triangulate([obs(i,c,self.x,noise=(0,100) if i==2 else (0,0)) for i,c in enumerate(self.centers[:3])]))

    def test_covariance_and_refinement(self):
        est = triangulate([obs(i, c, self.x, noise=(i*.2, -i*.1)) for i, c in enumerate(self.centers)])
        self.assertIsNotNone(est.covariance_m)
        self.assertEqual(est.covariance_m.shape, (3, 3))
        eigvals = np.linalg.eigvalsh(est.covariance_m)
        self.assertTrue(np.all(eigvals > 0))
