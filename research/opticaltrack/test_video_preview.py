import importlib.util,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from video_preview import named_points,VideoSource
from hybrid_pose import ImageTrack

class VideoTests(unittest.TestCase):
    def test_names_preserve_proxies(self):
        p=np.tile([10.,20.],(33,1));v=np.ones(33,bool);v[11]=False;p[11]=np.nan
        d=named_points(ImageTrack(p,v,'flow',0.,.03,'propagated'))
        self.assertIn('nose',d);self.assertIn('hip_midpoint',d)
        self.assertNotIn('shoulder_midpoint',d);self.assertNotIn('neck',d)
    def test_no_directory_input(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): VideoSource(d)
    @unittest.skipUnless(importlib.util.find_spec('cv2'),'optional OpenCV')
    def test_video_rows_no_metric_claim(self):
        import cv2
        class Detector:
            def infer(self,rgb):
                return [SimpleNamespace(pixels=np.tile([32.,32.,.9,.9],(33,1)))]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'clip.avi'
            w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),30,(96,96))
            self.assertTrue(w.isOpened())
            im=np.random.default_rng(2).integers(0,256,(96,96,3),dtype=np.uint8)
            for _ in range(4):w.write(im)
            w.release()
            rows=list(VideoSource(path,limit=3,detector_factory=Detector))
            self.assertEqual(len(rows),3)
            self.assertTrue(rows[1]['cameras'][0]['landmarks'])
            self.assertEqual(rows[1]['observations'],{})
            self.assertEqual(rows[1]['tracks'],{})
            self.assertIsNone(rows[1]['calibration_id'])
            self.assertFalse(rows[1]['vr_output'])
            self.assertAlmostEqual(rows[2]['capture_s'],2/30)
