import tempfile
import unittest
import json
from pathlib import Path
from viewer import build
from adapter_experiment import observation_session

class ViewerTests(unittest.TestCase):
    def test_export(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'demo.html'
            self.assertEqual(build(((t,e) for t,_,e in observation_session(1,3,(0,),frames=5)),p),5)
            s=p.read_text()
            payload=s.split('<script id="payload" type="application/json">')[1].split('</script>')[0]
            self.assertEqual(len(json.loads(payload)['frames']),5)
            self.assertNotIn('<!--PAYLOAD-->',s)
            self.assertNotIn('https://',s)
