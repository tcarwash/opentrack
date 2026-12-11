import tempfile
import unittest
import numpy as np
from adapters import FeatureHistory,ReliabilityModel,train,FEATURES
from spatial import JointEstimate
from adapter_experiment import session

class AdapterTests(unittest.TestCase):
    def test_history_causal_and_gap(self):
        h=FeatureHistory()
        e=lambda x: {'head':JointEstimate(np.array([x,0,0]),0.,'depth',('a',))}
        first=h.update(0.,e(0))['head']
        self.assertEqual(first[2],0)
        second=h.update(.03,e(.5))['head']
        self.assertAlmostEqual(second[5],.5)
        self.assertEqual(h.update(1.,e(0))['head'][2],0)
        with self.assertRaises(ValueError): h.update(.9,e(0))
    def test_model_roundtrip(self):
        rng=np.random.default_rng(4); x=rng.normal(size=(200,len(FEATURES))); y=x[:,5]>0
        m=train(x,y)
        self.assertGreater(np.mean((m.score(x)>.5)==y),.9)
        with tempfile.TemporaryDirectory() as d:
            m.save(d+'/m.json')
            restored=ReliabilityModel.load(d+'/m.json')
            np.testing.assert_allclose(restored.score(x),m.score(x))
        with self.assertRaises(ValueError): m.score(np.zeros(2))
    def test_session_reproducibility(self):
        a=session(42,1,(0,),frames=8); b=session(42,1,(0,),frames=8)
        np.testing.assert_array_equal(a[0],b[0]); np.testing.assert_array_equal(a[1],b[1])
        self.assertEqual(a[2],136)

if __name__=='__main__': unittest.main()
