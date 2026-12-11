"""First-order stereo observability; conditional on ideal calibration/time.

Not a calibrated confidence interval: ignores association, lens/extrinsic
errors, clock uncertainty, occlusion and correlated detector residuals.
"""
import numpy as np
from spatial import reconstruct
from rgbd_policy import depth_preferred

def stereo_covariance(point,observations,pixel_sigma=0.75):
    p=np.asarray(point,float)
    if p.shape!=(3,) or not np.isfinite(p).all() or not np.isfinite(pixel_sigma) or pixel_sigma<=0:raise ValueError('invalid uncertainty inputs')
    rows=[];ids=set()
    for o in observations:
        if o.camera.camera_id in ids:raise ValueError('duplicate camera')
        ids.add(o.camera.camera_id)
        if o.confidence<.25:continue
        P=o.camera.projection;q=P@np.r_[p,1.]
        if q[2]<=1e-8:return None
        J=(P[:2,:3]*q[2]-q[:2,None]*P[2,:3])/q[2]**2
        rows.extend(J*np.sqrt(o.confidence)/pixel_sigma)
    if len(rows)<4:return None
    _,s,vh=np.linalg.svd(rows,full_matrices=False)
    if len(s)!=3 or s[-1]<1e-7:return None
    return (vh.T/s**2)@vh

def gated_reconstruct(observations,*,max_sigma_m=.06,pixel_sigma=.75):
    if not np.isfinite(max_sigma_m) or max_sigma_m<=0:raise ValueError('invalid gate')
    obs=list(observations)
    # Use preferred depth only if independently consistent; gate its assumed noise.
    e=depth_preferred(obs)
    if e is None:return None
    if e.kind=='depth':
        supporting=[o for o in obs if o.camera.camera_id in e.camera_ids and o.depth_m is not None]
        if not supporting or max(o.depth_sigma_m for o in supporting)>max_sigma_m:return None
        return e
    # Do not treat existing correlated RGB-D blend as independent information.
    e=reconstruct(obs,depth_blend=0.)
    if e is None or e.kind!='triangulated':return None
    cov=stereo_covariance(e.position_m,[o for o in obs if o.camera.camera_id in e.camera_ids],pixel_sigma)
    if cov is None or np.sqrt(np.linalg.eigvalsh(cov)[-1])>max_sigma_m:return None
    return e
