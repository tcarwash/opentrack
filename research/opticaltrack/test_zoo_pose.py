import unittest
import numpy as np
from zoo_pose import semantic_pixels

class ZooPoseTests(unittest.TestCase):
    def test_semantic_proxies(self):
        p=np.ones((33,4)); p[11,:2]=[2,4]; p[12,:2]=[6,8]
        out=semantic_pixels(p)
        np.testing.assert_array_equal(out['shoulder_midpoint'][:2],[4,6])
        self.assertNotIn('neck',out); self.assertNotIn('head',out)
        p[12,2]=.1
        self.assertNotIn('shoulder_midpoint',semantic_pixels(p))
    def test_invalid(self):
        with self.assertRaises(ValueError): semantic_pixels(np.zeros((32,4)))
