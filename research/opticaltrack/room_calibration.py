"""Estimate camera extrinsics from known noncoplanar room control points.

Requires independently calibrated intrinsics and measured world coordinates.
Validation points must be disjoint from fit points and cover the tracking
volume. This is not automatic room mapping or a planar-board calibrator.
"""
from dataclasses import dataclass
import numpy as np
from calibration import CalibratedCamera
from spatial import Camera
from vision import rigid_pose

@dataclass(frozen=True)
class ExtrinsicFit:
    calibration: CalibratedCamera
    fit_inliers: int
    fit_rms_px: float
    validation_rms_px: float
    validation_max_px: float

def estimate_extrinsics(camera_id,K,distortion,width,height,fit_world,fit_pixels,
                        check_world,check_pixels,*,gate_px=2.,validation_gate_px=3.):
    x,u,y,v=map(lambda a:np.asarray(a,float),(fit_world,fit_pixels,check_world,check_pixels))
    if (x.ndim!=2 or x.shape[1]!=3 or u.shape!=(len(x),2) or
        y.ndim!=2 or y.shape[1]!=3 or v.shape!=(len(y),2) or len(y)<4 or
        not all(np.isfinite(a).all() for a in (x,u,y,v)) or
        not np.isfinite([gate_px,validation_gate_px]).all() or min(gate_px,validation_gate_px)<=0):
        raise ValueError('invalid control points')
    if len(x)<6 or np.linalg.matrix_rank(y-y.mean(axis=0))<3: return None
    if np.any(np.linalg.norm(x[:,None]-y[None,:],axis=2)<1e-6):
        raise ValueError('validation overlaps fit points')
    if min(len(np.unique(x,axis=0))/len(x),len(np.unique(y,axis=0))/len(y))<1:
        raise ValueError('duplicate control points')
    probe=CalibratedCamera(Camera(camera_id,K,np.eye(3),np.zeros(3)),width,height,distortion)
    for a in (u,v):
        if np.any(a<0) or np.any(a[:,0]>=width) or np.any(a[:,1]>=height):
            raise ValueError('control point outside image')
    undistorted=probe.undistort(u); held=probe.undistort(v)
    fit=rigid_pose(x,undistorted,probe.camera.K,gate_px=gate_px)
    if fit is None: return None
    r,t,inliers,rms=fit
    cal=CalibratedCamera(Camera(camera_id,K,r,t),width,height,distortion)
    try: predicted=np.array([cal.camera.project(p)[0] for p in y])
    except ValueError: return None
    errors=np.linalg.norm(predicted-held,axis=1)
    if np.max(errors)>validation_gate_px: return None
    return ExtrinsicFit(cal,len(inliers),rms,float(np.sqrt(np.mean(errors**2))),float(np.max(errors)))
