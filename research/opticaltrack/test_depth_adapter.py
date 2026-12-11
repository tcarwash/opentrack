import unittest
import numpy as np
from depth_adapter import calibrate_relative_inverse_depth

class DepthAdapterTests(unittest.TestCase):
    def setUp(self):
        self.z=np.array([1.,1.3,1.6,2.,2.5,3.,3.5,4.])
        self.x=(1/self.z-.2)/.7
        self.vz=np.array([1.2,1.8,2.8])
        self.vx=(1/self.vz-.2)/.7
    def fit(self,z=None,vz=None):
        return calibrate_relative_inverse_depth(self.x,self.z if z is None else z,
                    self.vx,self.vz if vz is None else vz)
    def test_exact(self):
        c=self.fit()
        self.assertIsNotNone(c)
        np.testing.assert_allclose(c.predict(self.vx).depth_m,self.vz,atol=1e-9)
        self.assertEqual(c.predict(self.vx).kind,'inferred')
    def test_bad_anchor(self):
        z=self.z.copy(); z[3]=20
        c=self.fit(z=z)
        self.assertIsNotNone(c)
        np.testing.assert_allclose(c.predict(self.vx).depth_m,self.vz,atol=1e-9)
    def test_extrapolation(self):
        p=self.fit().predict([self.x.max()+1,np.nan,self.vx[0]])
        self.assertEqual(p.valid.tolist(),[False,False,True])
        self.assertTrue(np.isnan(p.depth_m[:2]).all())
    def test_bad_validation(self):
        self.assertIsNone(self.fit(vz=self.vz+1))
    def test_weak_anchor_range(self):
        self.assertIsNone(calibrate_relative_inverse_depth(self.x,np.full(8,2.),self.vx,self.vz))
    def test_invalid_anchor(self):
        with self.assertRaises(ValueError): self.fit(z=self.z*-1)
