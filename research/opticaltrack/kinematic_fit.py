"""Robust, personalized segment-length fitting in metric world coordinates.

This is a soft positional kinematic solver, not an anatomical rotation solver.
Never emit its adjusted positions as independent measurements. Calibration is
separate from fitting. Unobserved joints are not fabricated.
"""
from dataclasses import dataclass
import numpy as np
from skeleton_prior import EDGES


@dataclass(frozen=True)
class SegmentPrior:
    length_m: float
    sigma_m: float
    samples: int


def calibrate(frames, *, min_samples=8):
    if min_samples<3: raise ValueError('min_samples must be at least 3')
    samples={e:[] for e in EDGES}
    for frame in frames:
        for edge,values in samples.items():
            a,b=(frame.get(n) for n in edge)
            if not all(e is not None and e.kind=='triangulated' and len(e.camera_ids)>=3 for e in (a,b)): continue
            d=float(np.linalg.norm(a.position_m-b.position_m))
            if np.isfinite(d) and .015<d<1.5: values.append(d)
    result={}
    for edge,values in samples.items():
        if len(values)<min_samples: continue
        v=np.asarray(values); med=np.median(v); mad=np.median(np.abs(v-med))
        inliers=v[np.abs(v-med)<=max(.035,4*1.4826*mad)]
        if len(inliers)<min_samples: continue
        length=float(np.median(inliers)); spread=float(1.4826*np.median(np.abs(inliers-length)))
        result[edge]=SegmentPrior(length,max(.018,spread),len(inliers))
    return result


@dataclass(frozen=True)
class FittedJoint:
    position_m: np.ndarray
    kind: str
    original_kind: str


def fit(estimates,priors,*,iterations=6,max_shift_m=.15):
    """Bounded robust least-squares, with metric residuals and soft priors.

    Camera support determines heuristic observation weighting, not calibrated
    covariance. A strong observation can override the body prior. No missing
    joints are synthesized. All adjusted coordinates carry 'constrained' kind.
    """
    if not isinstance(iterations,int) or not 1<=iterations<=20 or not np.isfinite(max_shift_m) or max_shift_m<=0:
        raise ValueError('invalid fit limits')
    names=sorted(n for n,e in estimates.items() if e is not None)
    if not names: return {}
    ids={n:i for i,n in enumerate(names)}
    initial=np.array([estimates[n].position_m for n in names],dtype=float)
    if initial.shape!=(len(names),3) or not np.isfinite(initial).all(): raise ValueError('invalid positions')
    x=initial.copy()
    # Anchors: three-plus triangulating cameras get higher weight than depth.
    weights=np.array([1/(.012 if len(estimates[n].camera_ids)>=3 and estimates[n].kind=='triangulated'
                        else .035 if estimates[n].kind=='triangulated' else .065)**2 for n in names])
    edges=[]
    for (a,b),p in priors.items():
        if a not in ids or b not in ids: continue
        if not np.isfinite([p.length_m,p.sigma_m]).all() or min(p.length_m,p.sigma_m)<=0: raise ValueError('invalid prior')
        edges.append((ids[a],ids[b],p))
    # IRLS Gauss-Newton. Keep observation anchors robust but never discard
    # them; clamp step and total displacement to avoid uncontrolled snapping.
    for _ in range(iterations):
        delta=x-initial
        residual=np.linalg.norm(delta,axis=1)
        w=weights*np.minimum(1.,.08/np.maximum(residual,1e-9))
        h=np.diag(np.repeat(w,3)); g=(w[:,None]*delta).ravel()
        for a,b,p in edges:
            v=x[a]-x[b]; d=np.linalg.norm(v)
            if d<1e-8: continue
            r=d-p.length_m; u=v/d
            # Robust prior: avoid forcing the model onto a real unusual pose.
            ew=1/p.sigma_m**2 * min(1.,.10/max(abs(r),1e-9))
            j=np.zeros(x.size); j[3*a:3*a+3]=u; j[3*b:3*b+3]=-u
            h+=ew*np.outer(j,j); g+=ew*j*r
        step=np.linalg.solve(h+np.eye(x.size)*1e-6,-g).reshape(-1,3)
        norm=np.linalg.norm(step,axis=1)
        x+=step*np.minimum(1.,.045/np.maximum(norm,1e-9))[:,None]
        change=x-initial; norm=np.linalg.norm(change,axis=1)
        x=initial+change*np.minimum(1.,max_shift_m/np.maximum(norm,1e-9))[:,None]
        if np.max(np.linalg.norm(step,axis=1))<1e-5: break
    return {n:FittedJoint(x[i].copy(),'constrained',estimates[n].kind) for i,n in enumerate(names)}
