import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from neural_head import decode,preprocess
from head_fusion import compare

def fixture():
    return {'quat':np.array([[0.,0,0,1.]]),'pos_size':np.array([[0.,0.,.5]]),'box':np.array([[-.5,-.5,.5,.5]]),'rotaxis_scales_tril':np.eye(3)[None]*.1}
class NeuralTests(unittest.TestCase):
    def test_decoder(self):
        o=decode(fixture(),np.array([100,100]),100)
        np.testing.assert_allclose(o['R'],np.eye(3))
        self.assertAlmostEqual(o['sigma_deg'],np.degrees(.1))
        self.assertEqual(o['box_px'],[75,75,50,50])
        f=fixture();f['quat'][0,3]=0;self.assertIsNone(decode(f,np.array([100,100]),100))
    def test_crop(self):
        x,c,s=preprocess(np.full((240,320,3),100,np.uint8),[100,80,40,50])
        self.assertEqual(x.shape,(1,1,129,129));self.assertEqual(s,70)
        np.testing.assert_allclose(x,-.05,atol=1e-6)
    def test_agreement_and_gates(self):
        n=decode(fixture(),np.array([100,100]),100)
        g={'R':Rotation.from_euler('y',10,degrees=True).as_matrix()}
        a=compare(g,n,[75,75,50,50])
        self.assertEqual(a['state'],'agreement')
        self.assertLess(a['neural_weight'],.35)
        self.assertGreater(Rotation.from_matrix(a['orientation']).magnitude(),0)
        self.assertEqual(compare(None,n,[75,75,50,50])['state'],'geometry_unavailable')
        self.assertEqual(compare(g,n,[0,0,50,50])['state'],'neural_quality_gate')
        self.assertEqual(compare({'R':Rotation.from_euler('y',40,degrees=True).as_matrix()},n,[75,75,50,50])['state'],'disagreement')
