"""Conservative neural/geometric orientation comparison.
Both estimates share camera pixels; no independent covariance fusion claim.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from head_motion import rotation

def overlap(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.shape!=(4,) or b.shape!=(4,) or not np.isfinite([a,b]).all() or min(*a[2:],*b[2:])<=0:return 0.
    wh=np.maximum(0,np.minimum(a[:2]+a[2:],b[:2]+b[2:])-np.maximum(a[:2],b[:2]))
    i=float(np.prod(wh))
    return i/(float(np.prod(a[2:])+np.prod(b[2:]))-i)

def compare(geometry,neural,detector_box,*,max_sigma_deg=12.,max_disagreement_deg=25.):
    if neural is None:return {'state':'neural_unavailable','orientation':None}
    if neural['sigma_deg']>max_sigma_deg or overlap(detector_box,neural['box_px'])<.45:
        return {'state':'neural_quality_gate','orientation':None}
    r=rotation(neural['R'])
    if geometry is None:return {'state':'geometry_unavailable','orientation':None}
    g=rotation(geometry['R'])
    delta=(r*g.inv()).as_rotvec()
    disagreement=float(np.degrees(np.linalg.norm(delta)))
    if disagreement>max_disagreement_deg:return {'state':'disagreement','orientation':None,'disagreement_deg':disagreement}
    # Heuristic bounded influence. No assumption of independent estimates.
    weight=.35*max(0.,1-neural['sigma_deg']/max_sigma_deg)
    result=Rotation.from_rotvec(weight*delta)*g
    return {'state':'agreement','orientation':result.as_matrix().tolist(),'disagreement_deg':disagreement,'neural_weight':weight}
