"""Experimental depth-preference policy for weak stereo geometry.

Use a single registered depth only when it independently reprojects into all
available views, and reject conflicting depth. This is a heuristic, not a
calibrated covariance estimate. Preserve source semantics.
"""
import numpy as np
from spatial import JointEstimate,reconstruct

def depth_preferred(observations,*,max_skew_s=.012,reprojection_px=2.,depth_gate_m=.08):
    obs=list(observations)
    if not np.isfinite([max_skew_s,reprojection_px,depth_gate_m]).all() or min(max_skew_s,reprojection_px,depth_gate_m)<=0:
        raise ValueError('invalid depth policy gates')
    # Reuse base validation; do not bypass duplicate camera or time checks.
    baseline=reconstruct(obs,max_skew_s=max_skew_s)
    obs=[o for o in obs if o.confidence>=.25]
    if not obs or max(o.capture_s for o in obs)-min(o.capture_s for o in obs)>max_skew_s:return None
    depths=[(o,o.camera.backproject(o.pixel,o.depth_m)) for o in obs if o.depth_m is not None and np.isfinite(o.depth_m) and o.depth_m>0]
    if not depths:return baseline
    if any(np.linalg.norm(a[1]-b[1])>depth_gate_m for i,a in enumerate(depths) for b in depths[i+1:]):return baseline
    points=[]
    for o,p in depths:
        try:
            if all(np.linalg.norm(v.camera.project(p)[0]-v.pixel)<=reprojection_px for v in obs):
                points.append(p)
        except ValueError:continue
    if len(points)!=len(depths):return baseline
    return JointEstimate(np.mean(points,axis=0),float(np.mean([o.capture_s for o,_ in depths])),
                         'depth',tuple(o.camera.camera_id for o,_ in depths))
