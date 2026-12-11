"""Anatomically constrained short-horizon predictions, not measurements.

Use only fresh corroborated anchors and separately calibrated segment lengths.
Never extend the temporal prediction horizon or recursively infer neighbors.
"""
from dataclasses import dataclass
import numpy as np
from kinematic_fit import SegmentPrior
from temporal import TrackOutput

@dataclass(frozen=True)
class OcclusionOutput:
    position_m: np.ndarray
    timestamp_s: float
    last_observation_s: float
    anchors: tuple[str,...]
    kind: str='constrained_prediction'


def sphere_projection(p,a,r):
    v=p-a; d=np.linalg.norm(v)
    if d<1e-8: return None
    return a+v*r/d


def circle_projection(p,a,b,ra,rb):
    """Nearest point on intersection of two spheres; ambiguous axis -> None."""
    v=b-a; d=np.linalg.norm(v)
    if d<1e-8 or d>ra+rb or d<abs(ra-rb): return None
    axis=v/d
    along=(ra*ra-rb*rb+d*d)/(2*d)
    radius=np.sqrt(max(0.,ra*ra-along*along))
    center=a+axis*along
    perpendicular=p-center-axis*np.dot(p-center,axis)
    n=np.linalg.norm(perpendicular)
    if radius<1e-8: return center
    if n<1e-8: return None
    return center+perpendicular*radius/n


def refine_predictions(tracked,raw,priors,*,max_age=.10,max_shift=.12,strength=.8):
    """Return adjustments for supported predictions only; raw tracks unchanged.

    Soft projection is a heuristic, not a probabilistic estimate. A single
    anchor constrains radius but cannot resolve limb direction. Two anchors
    leave a circle of possibilities, resolved by the existing prediction.
    """
    if not np.isfinite([max_age,max_shift,strength]).all() or min(max_age,max_shift)<=0 or not 0<strength<=1:
        raise ValueError('invalid limits')
    out={}
    for name,o in tracked.items():
        if o is None or o.kind!='prediction' or not 0<o.timestamp_s-o.last_observation_s<=max_age+1e-9: continue
        anchors=[]
        for edge,prior in priors.items():
            if name not in edge or prior.samples<8 or not np.isfinite([prior.length_m,prior.sigma_m]).all() or not 0<prior.length_m or not 0<prior.sigma_m<=.04:
                continue
            other=edge[1] if edge[0]==name else edge[0]
            q=tracked.get(other); e=raw.get(other)
            if (q is None or q.kind!='observation' or e is None or e.kind!='triangulated'
                or len(e.camera_ids)<2 or abs(q.timestamp_s-o.timestamp_s)>1e-9
                or abs(e.capture_s-o.timestamp_s)>.012000001): continue
            anchors.append((other,np.asarray(q.position_m),prior.length_m))
        # More than two anchors require a general solver; do not arbitrarily
        # choose among conflicting torso constraints.
        if not 1<=len(anchors)<=2: continue
        p=np.asarray(o.position_m)
        if len(anchors)==1:
            _,a,r=anchors[0]; target=sphere_projection(p,a,r)
        else:
            _,a,ra=anchors[0]; _,b,rb=anchors[1]
            target=circle_projection(p,a,b,ra,rb)
        if target is None or not np.isfinite(target).all(): continue
        delta=target-p
        if np.linalg.norm(delta)>max_shift: continue
        out[name]=OcclusionOutput(p+strength*delta,o.timestamp_s,o.last_observation_s,tuple(a[0] for a in anchors))
    return out
