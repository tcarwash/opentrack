import unittest,threading
import numpy as np
from calibration import Calibration,CalibratedCamera
from simulate import rig
from biomechanics import articulated_pose
from pipeline import Landmark
from multi_person import associate_people,reconstruct_people
from camera_workers import CameraWorkers

class MultiPersonTests(unittest.TestCase):
    def setUp(self):
        self.cal=Calibration([CalibratedCamera(c,640,480) for c in rig(3)])
        # Vertical offset makes the two sets geometrically separable.
        self.truth=[articulated_pose(0),{n:p+[.2,.8,0] for n,p in articulated_pose(.4).items()}]
    def views(self):
        v={}
        for cid,c in self.cal.by_id.items():
            v[cid]=[{n:Landmark(tuple(c.camera.project(p)[0])) for n,p in truth.items()} for truth in self.truth]
        v['cam1'].reverse();return v
    def test_permuted_people(self):
        views=self.views()
        r=reconstruct_people(self.cal,views,'cam0',{i:0. for i in views},{i:.001 for i in views})
        self.assertEqual(len(r),2)
        for j,ids,es in r:
            self.assertEqual(len(ids),3)
            for n,e in es.items():np.testing.assert_allclose(e.position_m,self.truth[j][n],atol=1e-7)
    def test_ambiguous_duplicate(self):
        views=self.views();views['cam1']=[views['cam1'][1]]*2;views.pop('cam2')
        self.assertEqual(associate_people(self.cal,views,'cam0'),[])
    def test_time_gate(self):
        views=self.views()
        self.assertFalse(reconstruct_people(self.cal,views,'cam0',{'cam0':0.,'cam1':.03,'cam2':.03},{i:.001 for i in views}))
    def test_worker_ownership(self):
        class D:
            def __init__(self):self.thread=threading.get_ident()
            def infer(self,x):
                if threading.get_ident()!=self.thread:raise RuntimeError('wrong owner')
                return x*2
        with CameraWorkers(['a','b'],D) as w:
            self.assertEqual(w.infer({'a':2,'b':3}),{'a':4,'b':6})
            self.assertEqual(w.infer({'a':4,'b':5}),{'a':8,'b':10})
