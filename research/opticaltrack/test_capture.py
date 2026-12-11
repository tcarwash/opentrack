import shutil
import unittest
import numpy as np
from capture import capture_frames

class CaptureTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg not available')
    def test_synthetic_video(self):
        frames=list(capture_frames(width=160,height=120,fps=15,count=5))
        self.assertEqual(len(frames),5)
        self.assertEqual(frames[0]['rgb'].shape,(120,160,3))
        self.assertTrue(np.any(frames[0]['rgb']!=frames[-1]['rgb']))
        self.assertEqual([f['sequence'] for f in frames],list(range(5)))
        self.assertTrue(all(a['arrival_monotonic_ns']<=b['arrival_monotonic_ns'] for a,b in zip(frames,frames[1:])))
        self.assertEqual(frames[0]['timestamp_kind'],'host_arrival')
    def test_invalid_limits(self):
        with self.assertRaises(ValueError):
            list(capture_frames(count=0))
