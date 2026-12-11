import tempfile
import unittest
from pathlib import Path
import numpy as np
from replay import write_recording,read_recording
from spatial import JointEstimate
from temporal import TemporalTracker
from adapter_experiment import observation_session

class ReplayTests(unittest.TestCase):
    def test_roundtrip_and_deterministic_tracking(self):
        frames=[(t,e) for t,_,e in observation_session(321,3,(0,),frames=12)]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'session.jsonl'
            write_recording(p,frames,calibration_id='synthetic-rig-3')
            recovered=list(read_recording(p,calibration_id='synthetic-rig-3'))
            a,b=TemporalTracker(),TemporalTracker()
            for (t,e),(u,f) in zip(frames,recovered,strict=True):
                self.assertEqual(t,u)
                aa,bb=a.update(t,e),b.update(u,f)
                self.assertEqual(aa.keys(),bb.keys())
                for j in aa:
                    if aa[j] is None: self.assertIsNone(bb[j]); continue
                    self.assertEqual(aa[j].kind,bb[j].kind)
                    np.testing.assert_array_equal(aa[j].position_m,bb[j].position_m)
            with self.assertRaises(ValueError):
                list(read_recording(p,calibration_id='wrong'))
            with self.assertRaises(FileExistsError):
                write_recording(p,frames,calibration_id='synthetic-rig-3')
    def test_stale_and_inferred_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            for i,e in enumerate([JointEstimate(np.zeros(3),0.,'depth',('a',)),
                                    JointEstimate(np.zeros(3),1.,'inferred',('a',))]):
                with self.assertRaises(ValueError):
                    write_recording(Path(d)/str(i),[(1.,{'head':e})],calibration_id='a')
