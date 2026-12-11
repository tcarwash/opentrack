import json,tempfile,unittest
from pathlib import Path
from diagnostic_recording import DiagnosticRecorder

class RecordingTests(unittest.TestCase):
    def test_limit_and_no_raw_images(self):
        with tempfile.TemporaryDirectory() as d:
            r=DiagnosticRecorder(d,max_frames=2);s=r.start()
            for i in range(3):r.append({'mode':'video','sequence':i,'cameras':[{'id':'cam0','jpeg':'private','landmarks':{}}]})
            self.assertEqual(r.status()['state'],'limit reached')
            rows=[json.loads(x) for x in (Path(d)/s['file']).read_text().splitlines()]
            self.assertEqual(len(rows),3)
            self.assertFalse(rows[0]['raw_images'])
            self.assertNotIn('jpeg',rows[1]['cameras'][0])
            self.assertEqual(rows[1]['mode'],'video')
            self.assertNotEqual(r.start()['file'],s['file']);r.stop()
