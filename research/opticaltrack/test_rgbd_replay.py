import json,tempfile,unittest
from pathlib import Path
import numpy as np
from calibration import Calibration,CalibratedCamera
from spatial import Camera
from rgbd_capture import registered_mm
from rgbd_replay import write_frame,RGBDReplay

class ReplayTests(unittest.TestCase):
    def test_roundtrip_and_calibration(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            c=CalibratedCamera(Camera('a',[[100,0,4],[0,100,4],[0,0,1]],np.eye(3),np.zeros(3)),9,9)
            cal=Calibration([c]);cal.save(root/'cal.json')
            z=np.full((9,9),1500.);v=z>0;v[0,0]=False
            f=registered_mm(c,np.zeros((9,9,3),np.uint8),z,v,0.,.001,cal.id)
            write_frame(root/'a.npz',f)
            manifest=root/'m.json';manifest.write_text(json.dumps({'schema':'opticaltrack.rgbd-replay','version':1,'calibration':'cal.json','frames':['a.npz'],'depth_kind':'registered_optical_z_mm'}))
            out=list(RGBDReplay(manifest))[0]
            np.testing.assert_array_equal(out.valid,v);np.testing.assert_allclose(out.depth_m[v],1.5)
            bad=registered_mm(c,f.rgb,z,v,1.,1.,'wrong')
            write_frame(root/'b.npz',bad)
            data=json.loads(manifest.read_text());data['frames']=['b.npz'];manifest.write_text(json.dumps(data))
            with self.assertRaises(ValueError):list(RGBDReplay(manifest))
