"""Retain only current-frame neural body-relative estimates, never room positions."""
import numpy as np
from zoo_pose import LANDMARKS

class RelativeDetector:
    def __init__(self,detector):
        self.detector=detector;self.latest=None
    def clear(self):self.latest=None
    def infer(self,rgb):
        out=self.detector.infer(rgb)
        self.latest=out[0] if len(out)==1 else None
        return out

def relative_points(pose,track):
    if pose is None or track.kind!='detector':return {}
    body=np.asarray(getattr(pose,'relative_body',[]),float)
    valid=np.asarray(track.valid,bool)
    if body.shape!=(33,3) or valid.shape!=(33,) or not np.isfinite(body).all():return {}
    if not valid[23] or not valid[24]:return {}
    center=(body[23]+body[24])/2
    # Model image-aligned axes: display x right, y up, z backward by
    # flipping image y and optical z. No claim of room registration.
    p=(body-center)*[1.,-1.,-1.]
    if np.max(np.linalg.norm(p,axis=1))>5:return {}
    result={n:{'p':p[i].tolist(),'kind':'inferred'} for n,i in LANDMARKS.items() if valid[i]}
    if valid[0]:result['nose']={'p':p[0].tolist(),'kind':'inferred'}
    for name,a,b in [('shoulder_midpoint',11,12),('hip_midpoint',23,24)]:
        if valid[a] and valid[b]:result[name]={'p':((p[a]+p[b])/2).tolist(),'kind':'inferred'}
    return result
