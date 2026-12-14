import unittest
import numpy as np,cv2
from scipy.spatial.transform import Rotation
from calibration import Calibration,CalibratedCamera
from spatial import Camera
from stereo_calibrate import fit,board
from stereo_tracking import points,hands

class Tests(unittest.TestCase):
    def test_calibrate_and_holdout(self):
        rng=np.random.default_rng(32);b=board();obj=b.getChessboardCorners()
        k=np.array([[690.,0,320],[0,690.,240],[0,0,1.]])
        r=Rotation.from_euler('y',12,degrees=True).as_matrix();t=np.array([-.18,.01,0.])
        views=[]
        for i in range(48):
            rv=Rotation.from_euler('xyz',rng.uniform([-32,-32,-18],[32,32,18]),degrees=True).as_rotvec()
            tr=np.array([rng.uniform(-.22,.22),rng.uniform(-.18,.11),rng.uniform(.40,.76)])
            a=cv2.projectPoints(obj,rv,tr,k,None)[0].reshape(-1,2)
            rr=r@cv2.Rodrigues(rv)[0];tt=r@tr+t
            z=cv2.projectPoints(obj,cv2.Rodrigues(rr)[0],tt,k,None)[0].reshape(-1,2)
            mask=np.all((a>5)&(a<[635,475])&(z>5)&(z<[635,475]),axis=1)
            if sum(mask)<10:continue
            ids=np.flatnonzero(mask)
            views.append(tuple({int(j):p[j]+rng.normal(0,.06,2) for j in ids} for p in (a,z)))
        cal,report=fit(views,b)
        print('synthetic calibration',report)
        self.assertTrue(report['accepted']);self.assertIsNotNone(cal)
        self.assertAlmostEqual(report['baseline_m'],np.linalg.norm(t),delta=.008)
        self.assertLess(report['holdout_cross_max_rms_px'],1.)
        # A camera moved after calibration: wrong held-out positions must reject.
        corrupted=list(views)
        for i in range(0,len(corrupted),4):
            a,z=corrupted[i];corrupted[i]=(a,{k:p+np.array([9.,-6.]) for k,p in z.items()})
        bad,rep=fit(corrupted,b)
        self.assertIsNone(bad);self.assertFalse(rep['accepted'])
    def test_geometry_and_hand_matching(self):
        k=np.array([[700.,0,320],[0,700.,240],[0,0,1.]])
        B=np.diag([1.,-1.,-1.])
        cal=Calibration([CalibratedCamera(Camera('front',k,B,[0,0,0]),640,480),CalibratedCamera(Camera('side',k,B,[-.20,0,0]),640,480)])
        p={'0':np.array([0.,-.06,-.8])}
        for f,m in enumerate((1,5,9,13,17)):
            for j in range(4):p[str(m+j)]=np.array([(f-2)*.022,j*.021,-.80+.003*f])
        hs=[{'confidence':.98,'points':{key:c.camera.project(x)[0] for key,x in p.items()}} for c in cal.cameras]
        x=points(hs[0]['points'],hs[1]['points'],cal,[1.,1.01])
        self.assertEqual(len(x),21)
        for key,v in x.items():np.testing.assert_allclose(v.position_m,p[key],atol=1e-6)
        self.assertEqual(points(hs[0]['points'],hs[1]['points'],cal,[1.,1.1]),{})
        self.assertEqual(len(hands([hs[0]],[hs[1]],cal,[1,1.01])),1)
        self.assertEqual(hands([hs[0]],[hs[1],hs[1]],cal,[1,1.01]),[])
        shifted={k:np.array(v)+[0,25] for k,v in hs[1]['points'].items()}
        self.assertEqual(points(hs[0]['points'],shifted,cal,[1,1.01]),{})
if __name__=='__main__':unittest.main()
