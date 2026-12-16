"""Offline proof-of-concept: model-based 6DoF pose from two silhouettes only.

Synthetic binary masks are assumed known: this is NOT automatic segmentation,
object model discovery, or a physical calibration test. No camera devices used.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from spatial import Camera
from calibration import Calibration, CalibratedCamera



def rig():
    """Independent synthetic 640x480 stereo fixture; not a measured user rig."""
    k=np.array([[700.,0.,320.],[0.,700.,240.],[0.,0.,1.]])
    axes=np.diag([1.,-1.,-1.])
    return Calibration([
        CalibratedCamera(Camera('front',k,axes,[0.,0.,0.]),640,480),
        CalibratedCamera(Camera('side',k,axes,[-.2,0.,0.]),640,480)])


def project(cam,xyz):
    c=np.asarray(xyz)@cam.camera.R.T+cam.camera.t
    h=c@cam.camera.K.T
    return h[:,:2]/h[:,2,None],c[:,2]


def corners(bounds):
    lo,hi=np.asarray(bounds,float)
    return np.asarray([[x,y,z] for x in (lo[0],hi[0])
                       for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])


def render(cal,shapes,r,t):
    result=[]
    for camera in cal.cameras:
        mask=np.zeros((camera.height,camera.width),np.uint8)
        for bounds in shapes:
            world=corners(bounds)@r.T+t
            uv,z=project(camera,world)
            if not np.isfinite(uv).all() or np.min(z)<=0:raise ValueError('behind camera')
            contour=cv2.convexHull(np.round(uv).astype(np.int32))
            cv2.fillConvexPoly(mask,contour,255)
        result.append(mask)
    return result


def chamfer(predicted,truth):
    terms=[]
    for a,b in zip(predicted,truth):
        edge_a=cv2.Canny(a,80,180)>0
        edge_b=cv2.Canny(b,80,180)>0
        if not edge_a.any() or not edge_b.any():return 1e6
        dt_b=cv2.distanceTransform((~edge_b).astype(np.uint8),cv2.DIST_L2,3)
        dt_a=cv2.distanceTransform((~edge_a).astype(np.uint8),cv2.DIST_L2,3)
        # Symmetric chamfer discourages false shrinking of the rendered model.
        terms.append(float(np.mean(dt_b[edge_a])+.85*np.mean(dt_a[edge_b])))
    return float(np.mean(terms))


def fast_chamfer(target_masks):
    """Precompute one half of symmetric chamfer, preserving the loss."""
    ref=[]
    for b in target_masks:
        edge=cv2.Canny(b,80,180)>0
        dt=cv2.distanceTransform((~edge).astype(np.uint8),cv2.DIST_L2,3)
        ref.append((edge,dt))
    def score(predicted):
        total=0.
        for a,(ref_edge,dt) in zip(predicted,ref):
            edge=cv2.Canny(a,80,180)>0
            if not edge.any():return 1e6
            dt_a=cv2.distanceTransform((~edge).astype(np.uint8),cv2.DIST_L2,3)
            total+=float(np.mean(dt[edge])+.85*np.mean(dt_a[ref_edge]))
        return total/len(ref)
    return score


def fit(cal,shapes,truth,initial,*,cached=True):
    r0,t0=initial
    calls=0;cost=fast_chamfer(truth) if cached else lambda im:chamfer(im,truth)
    def score(q):
        nonlocal calls
        calls+=1
        r=Rotation.from_rotvec(q[:3]*.2).as_matrix()@r0
        t=t0+q[3:]*.04
        try:frames=render(cal,shapes,r,t)
        except ValueError:return 1e6
        return cost(frames)
    tick=perf_counter()
    opt=minimize(score,np.zeros(6),method='Powell',options={'maxiter':65,'maxfev':550,
            'xtol':.001,'ftol':.001})
    r=Rotation.from_rotvec(opt.x[:3]*.2).as_matrix()@r0
    t=t0+opt.x[3:]*.04
    return {'position_m':t.tolist(),'rotation':r.tolist(),'score':score(opt.x),
            'true_symmetric_chamfer':chamfer(render(cal,shapes,r,t),truth),
            'iterations':opt.nit,'evaluations':calls,'elapsed_ms':round((perf_counter()-tick)*1000,2),
            'success':bool(opt.success),'method':'cached-reference-contours' if cached else 'symmetric-chamfer'}


def run():
    cv2.setNumThreads(2)
    cal=rig()
    shapes=[([-.075,-.060,-.035],[.040,.025,.035]),([-.075,.005,-.035],[-.035,.095,.035])]
    truth_r=Rotation.from_euler('xyz',[10,-16,9],degrees=True).as_matrix()
    truth_t=np.array([.08,.005,-.88])
    guess_r=Rotation.from_euler('xyz',[6,-9,4],degrees=True).as_matrix()
    guess_t=truth_t+np.array([.019,-.014,.022])
    target=render(cal,shapes,truth_r,truth_t)
    initial=chamfer(render(cal,shapes,guess_r,guess_t),target)
    result=fit(cal,shapes,target,(guess_r,guess_t),cached=True)
    r=np.asarray(result['rotation']);t=np.asarray(result['position_m'])
    err_mm=1000*np.linalg.norm(t-truth_t)
    err_deg=np.degrees(Rotation.from_matrix(r@truth_r.T).magnitude())
    report={'source':'synthetic_asymmetric_shape_two_view_binary_masks',
            'initial_chamfer_px':round(initial,3),
            'final_chamfer_px':round(result['true_symmetric_chamfer'],3),
            'optimizer_cost':round(result['score'],3),
            'method':result['method'],
            'position_error_mm':round(float(err_mm),2),
            'rotation_error_deg':round(float(err_deg),2),
            'optimizer_evaluations':result['evaluations'],
            'elapsed_ms':result['elapsed_ms'],
            'solver_success':result['success'],
            'physical_validation':False,
            'notes':'Exact 3D mesh, known segmentation, provisional synthetic calibration, and near pose initial guess.'}
    print(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('debug/research/silhouette-pose.json'))
    a=p.parse_args();r=run();a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(r,indent=2)+'\n')
