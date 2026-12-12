import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from head_translation import pivot_position,relative_position,TranslationMotion,DEFAULT_PIVOT

def pose(r,t):
    return {'R':r.as_matrix(),'translation_model':np.asarray(t).tolist()}
class TranslationTests(unittest.TestCase):
    def test_fixed_pivot(self):
        for a in (-40,0,40):
            r=Rotation.from_euler('y',a,degrees=True)
            p=np.array([0.,0.,650.])
            e=pose(r,p-r.apply(DEFAULT_PIVOT))
            np.testing.assert_allclose(pivot_position(e),p,atol=1e-9)
        np.testing.assert_allclose(relative_position([65,0,650],[0,0,650]),[.1,0,0])
    def test_reset(self):
        h=TranslationMotion();r=Rotation.identity()
        a=h.update(0,pose(r,[0,0,600]),0)
        self.assertFalse(a['metric'])
        self.assertIsNone(h.update(.03,None,0))
        b=h.update(.06,pose(r,[80,0,600]),0)
        self.assertEqual(b['raw'],b['filtered'])
        c=h.update(.09,pose(r,[0,0,600]),1)
        self.assertEqual(c['raw'],c['filtered'])
