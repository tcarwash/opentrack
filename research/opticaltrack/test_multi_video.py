import unittest
import numpy as np
from calibration import Calibration,CalibratedCamera
from simulate import rig
from biomechanics import articulated_pose
from pipeline import Landmark
from association import select_views
from camera_inputs import validate_device

class AssociationTests(unittest.TestCase):
    def setUp(self):
        self.cal=Calibration([CalibratedCamera(c,640,480) for c in rig(3)])
    def views(self,bad=False):
        result={}
        for cid,c in self.cal.by_id.items():
            result[cid]={n:Landmark(tuple(c.camera.project(p+([0,.8,0] if bad and cid=='cam2' else [0,0,0]))[0]))
                         for n,p in articulated_pose(0).items()}
        return result
    def test_compatible_group(self):
        self.assertEqual(len(select_views(self.cal,self.views(),'cam0')),3)
    def test_incompatible_view(self):
        self.assertEqual(set(select_views(self.cal,self.views(True),'cam0')),{'cam0','cam1'})
    def test_explicit_device(self):
        self.assertEqual(validate_device('/dev/video2'),'/dev/video2')
        for p in ('0','https://example.com','/dev/random'):
            with self.assertRaises(ValueError):validate_device(p)
