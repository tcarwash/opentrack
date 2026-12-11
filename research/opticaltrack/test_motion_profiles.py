import unittest
import numpy as np
from motion_profiles import candidates,train_selector

class MotionProfileTests(unittest.TestCase):
    def test_constant_velocity(self):
        history=[(i/30,np.array([i/30,0.,0.])) for i in range(5)]
        f,p=candidates(history)
        np.testing.assert_allclose(p[1],[.2,0,0],atol=1e-10)
        self.assertEqual(f.shape,(7,))
    def test_gap(self):
        self.assertIsNone(candidates([(0.,np.zeros(3)),(.03,np.zeros(3)),(.2,np.zeros(3))]))
    def test_training(self):
        rng=np.random.default_rng(5); x=rng.normal(size=(100,7))
        y=np.column_stack((np.zeros(100),np.ones(100),np.full(100,2.)))
        m=train_selector(x,y)
        self.assertEqual(m.select(x[0]),0)
