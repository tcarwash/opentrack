import importlib.util,json,tempfile,unittest
from pathlib import Path
import numpy as np
from calibration_wizard import template,evaluate

@unittest.skipUnless(importlib.util.find_spec('cv2'),'optional OpenCV')
class WizardTests(unittest.TestCase):
    def test_template_rejects_unmeasured(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'survey.json';template(p)
            with self.assertRaises(ValueError):evaluate(p)
    def test_complete_survey_and_bad_holdout(self):
        import cv2
        from marker_calibration_experiment import scene
        rgb,K,r,t,world=scene()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'survey.json';data=template(p)
            cv2.imwrite(str(root/'cam0.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
            for i,corners in world.items():
                data['markers'][str(i)]={'center_m':corners.mean(axis=0).tolist(),
                    'right':[1,0,0],'up':[0,1,0],'black_square_m':.25}
            data['cameras'][0].update(K=K.tolist(),distortion=[0]*5)
            p.write_text(json.dumps(data));cal,report=evaluate(p)
            self.assertTrue(report['accepted']);self.assertEqual(cal.id,report['calibration_id'])
            data['markers']['5']['center_m'][0]+=.08
            p.write_text(json.dumps(data));cal,report=evaluate(p)
            self.assertIsNone(cal);self.assertFalse(report['accepted'])
