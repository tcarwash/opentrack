"""Known rigid marker constellation, independent calibrated camera estimates.

Object-to-world rotation and translation in metres. Reject coplanar geometry
and camera disagreement; no guessed HMD/controller geometry or IMU fusion.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from marker_calibration import marker_corners
from vision import detect_markers,rigid_pose
from segment_frames import rotation_distance

@dataclass(frozen=True)
class RigidEstimate:
    position_m: np.ndarray
    rotation: np.ndarray
    capture_s: float
    camera_ids: tuple
    rms_px: float
    kind: str='rigid_marker_pose'

def validate_model(markers):
    if not isinstance(markers,dict) or not 2<=len(markers)<=12:raise ValueError('need 2–12 measured markers')
    result={}
    for i,pts in markers.items():
        p=np.asarray(pts,float)
        if type(i) is not int or not 0<=i<50 or p.shape!=(4,3) or not np.isfinite(p).all():
            raise ValueError('invalid marker geometry')
        edges=np.roll(p,-1,axis=0)-p; lengths=np.linalg.norm(edges,axis=1)
        if min(lengths)<.005 or max(lengths)>1 or not np.allclose(lengths,lengths[0],rtol=.01) or abs(edges[0]@edges[1])>lengths[0]**2*.01 or not np.allclose(p[0]+p[2],p[1]+p[3],atol=1e-5):
            raise ValueError('marker corners must form ordered square')
        result[i]=p.copy()
    x=np.concatenate(list(result.values()))
    if np.linalg.svd(x-x.mean(axis=0),compute_uv=False)[-1]<.005:raise ValueError('constellation must span three dimensions')
    return result

def estimate_camera(camera,model,detections,t):
    model=validate_model(model)
    if not np.isfinite(t):raise ValueError('invalid time')
    ids=sorted(set(model)&set(detections))
    if len(ids)<2:return None
    x=np.concatenate([model[i] for i in ids]); uv=camera.undistort(np.concatenate([detections[i] for i in ids]))
    if np.linalg.svd(x-x.mean(axis=0),compute_uv=False)[-1]<.005:return None
    fit=rigid_pose(x,uv,camera.camera.K)
    if fit is None:return None
    r,tr,inliers,rms=fit
    # Whole-marker support and held-out residual on all visible corners.
    # A bad marker cannot be partially accepted as a good rigid measurement.
    if len(inliers)!=len(x):return None
    c=camera.camera
    return RigidEstimate(c.R.T@(tr-c.t),c.R.T@r,float(t),(c.camera_id,),rms)

def estimate_image(camera,model,rgb,t):
    if rgb.shape[:2]!=(camera.height,camera.width):raise ValueError('calibrated image size required')
    return estimate_camera(camera,model,detect_markers(rgb),t)

def fuse(estimates,*,max_skew_s=.012,max_translation_m=.035,max_rotation_deg=5.):
    es=list(estimates)
    if not es:return None
    if not np.isfinite([max_skew_s,max_translation_m,max_rotation_deg]).all() or min(max_skew_s,max_translation_m,max_rotation_deg)<=0:raise ValueError('invalid gates')
    if any(len(e.camera_ids)!=1 or not np.isfinite([*e.position_m,e.capture_s,e.rms_px]).all() or e.rotation.shape!=(3,3) or not np.allclose(e.rotation.T@e.rotation,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(e.rotation),1.) for e in es):raise ValueError('invalid camera estimates')
    ids=[e.camera_ids[0] for e in es]
    if len(ids)!=len(set(ids)):raise ValueError('duplicate camera')
    if max(e.capture_s for e in es)-min(e.capture_s for e in es)>max_skew_s:return None
    if any(np.linalg.norm(a.position_m-b.position_m)>max_translation_m or rotation_distance(a.rotation,b.rotation)>np.radians(max_rotation_deg) for a,b in combinations(es,2)):return None
    u,_,vh=np.linalg.svd(np.mean([e.rotation for e in es],axis=0))
    r=u@np.diag([1,1,np.linalg.det(u@vh)])@vh
    return RigidEstimate(np.mean([e.position_m for e in es],axis=0),r,float(np.mean([e.capture_s for e in es])),tuple(ids),float(np.sqrt(np.mean([e.rms_px**2 for e in es]))))

def example_model():
    # Generic 12 cm rigid test fixture, NOT measurements of any real headset.
    return {10:marker_corners([-.035,0,.035],[1,0,0],[0,1,0],.045),
            11:marker_corners([.035,0,-.015],[1,0,0],[0,1,0],.045),
            12:marker_corners([0,.055,0],[1,0,0],[0,0,-1],.045)}
