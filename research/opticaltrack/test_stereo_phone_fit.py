import unittest
import numpy as np,cv2
from scipy.spatial.transform import Rotation
from stereo_calibrate import fit,board

class PhoneFitTests(unittest.TestCase):
    def test_joint_metric_validation(self):
        rng=np.random.default_rng(32);b=board(.03,True);obj=b.getChessboardCorners()
        ks=[np.array([[f,0.,320],[0,f,240],[0,0,1.]]) for f in (690.,710.)]
        ds=[np.array([.08,-.2,0,0,0]),np.array([.1,-.25,0,0,0])]
        r=Rotation.from_euler('y',12,degrees=True).as_matrix();t=np.array([-.18,.01,0.])
        views=[]
        for i in range(80):
            rv=Rotation.from_euler('xyz',rng.uniform([-32,-32,-18],[32,32,18]),degrees=True).as_rotvec()
            tr=np.array([rng.uniform(-.22,.22),rng.uniform(-.18,.11),rng.uniform(.40,.76)])
            a=cv2.projectPoints(obj,rv,tr,ks[0],ds[0])[0].reshape(-1,2)
            z=cv2.projectPoints(obj,cv2.Rodrigues(r@cv2.Rodrigues(rv)[0])[0],r@tr+t,ks[1],ds[1])[0].reshape(-1,2)
            mask=np.all((a>5)&(a<[635,475])&(z>5)&(z<[635,475]),axis=1)
            ids=np.flatnonzero(mask)
            if len(ids)<6:continue
            views.append(tuple({int(j):p[j]+rng.normal(0,.035,2) for j in ids} for p in (a,z)))
            if len(views)==44:break
        cal,report=fit(views,b)
        self.assertIsNotNone(cal,report);self.assertTrue(report['accepted'])
        self.assertAlmostEqual(report['baseline_m'],np.linalg.norm(t),delta=.006)
        self.assertLess(report['holdout_metric_max_error_mm'],1.)
        # Both vertical mismatch and horizontal disparity mismatch must fail.
        for shift in ([0,8],[20,0]):
            broken=list(views)
            for i in range(0,len(broken),4):
                a,z=broken[i];broken[i]=(a,{k:p+shift for k,p in z.items()})
            cal,report=fit(broken,b)
            self.assertIsNone(cal,report);self.assertFalse(report['accepted'])
        print('Phone joint synthetic baseline, held-out geometry and disparity corruption checks passed')
if __name__=='__main__':unittest.main()
