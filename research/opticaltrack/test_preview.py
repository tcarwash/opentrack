import json,unittest,threading,urllib.request,urllib.error,time
from types import SimpleNamespace
from preview import Publisher,server_for,ReplaySource,SyntheticSource
import importlib.util
from pathlib import Path
import tempfile
from simulate import rig
from calibration import Calibration,CalibratedCamera
from replay import write_recording

class PreviewTests(unittest.TestCase):
    def test_http_routes(self):
        p=Publisher([]); server=server_for(p); thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
        try:
            base='http://127.0.0.1:'+str(server.server_port)
            with urllib.request.urlopen(base+'/') as r:
                self.assertIn(b'OpticalTrack',r.read()); self.assertIn('no-store',r.headers['Cache-Control'])
            with urllib.request.urlopen(base+'/snapshot') as r:
                self.assertEqual(json.load(r)['status'],'starting')
            with self.assertRaises(urllib.error.HTTPError): urllib.request.urlopen(base+'/../calibration.py')
            with self.assertRaises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(urllib.request.Request(base+'/snapshot',headers={'Host':'external.invalid'}))
            self.assertEqual(err.exception.code,403)
        finally: server.shutdown(); server.server_close(); thread.join(2)
    def test_publisher_end_and_error(self):
        p=Publisher([{'mode':'replay','capture_s':0.,'sequence':0}])
        p.thread.start(); p.thread.join(2.)
        self.assertEqual(json.loads(p.read())['status'],'ended')
        def fail():
            raise RuntimeError('test source failure')
            yield
        p=Publisher(fail()); p.thread.start(); p.thread.join(2.)
        self.assertEqual(json.loads(p.read())['status'],'error')
    def test_replay_has_no_camera_images(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); cal=Calibration([CalibratedCamera(c,640,480) for c in rig(2)])
            cal.save(root/'cal.json'); write_recording(root/'rec.jsonl',[(0.,{}),(.03,{})],calibration_id=cal.id)
            rows=list(ReplaySource(root/'cal.json',root/'rec.jsonl'))
            self.assertEqual(len(rows),2); self.assertIsNone(rows[0]['matched'])
            self.assertTrue(all(c['jpeg'] is None for c in rows[0]['cameras']))
            self.assertFalse(rows[0]['vr_output'])
    @unittest.skipUnless(importlib.util.find_spec('cv2'),'optional OpenCV')
    def test_synthetic_snapshot(self):
        source=iter(SyntheticSource(2)); row=next(source); second=next(source)
        self.assertEqual(row['mode'],'synthetic'); self.assertEqual(len(row['cameras']),2)
        self.assertTrue(all(c['jpeg'] for c in row['cameras']))
        self.assertTrue(row['observations']); self.assertFalse(row['vr_output'])
        self.assertTrue(second['tracks']); self.assertAlmostEqual(second['capture_s'],1/30)
