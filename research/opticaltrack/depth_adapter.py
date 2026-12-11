"""Calibrate relative inverse-depth predictions against independent metric anchors.

The output is *inferred*, even after calibration; never insert directly as
measured Kinect depth. Fit and validation are separated by caller-supplied anchors.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np


@dataclass(frozen=True)
class InferredDepth:
    depth_m: np.ndarray
    valid: np.ndarray
    kind: str = 'inferred'


@dataclass(frozen=True)
class RelativeDepthCalibration:
    scale: float
    shift: float
    min_relative: float
    max_relative: float
    validation_median_m: float
    validation_max_m: float

    def predict(self, relative):
        x=np.asarray(relative,dtype=float)
        inv=self.scale*x+self.shift
        valid=np.isfinite(x)&(x>=self.min_relative)&(x<=self.max_relative)&(inv>0)
        z=np.full(x.shape,np.nan)
        np.divide(1.,inv,out=z,where=valid)
        return InferredDepth(z,valid)


def calibrate_relative_inverse_depth(relative, depth_m, validation_relative, validation_depth_m,
                                     *, inverse_gate=.025, max_validation_error_m=.15):
    """Fit inverse metric depth = scale * relative + shift via pair consensus.

    Relative predictions must be from a model with affine inverse-depth
    semantics; arbitrary relative-depth models require a separate adapter.
    Reject unsupported extrapolation, weak anchor range, and bad validation.
    Callers must use independent validation anchors, and revalidate per
    model/session/frame as appropriate. No temporal consistency is assumed.
    """
    x,z,vx,vz=(np.asarray(a,dtype=float) for a in
              (relative,depth_m,validation_relative,validation_depth_m))
    if (x.ndim!=1 or z.shape!=x.shape or vx.ndim!=1 or vz.shape!=vx.shape or
            len(x)<5 or len(x)>128 or len(vx)<3 or
            not all(np.isfinite(a).all() for a in (x,z,vx,vz)) or
            np.any(z<=0) or np.any(vz<=0) or
            not np.isfinite([inverse_gate,max_validation_error_m]).all() or
            min(inverse_gate,max_validation_error_m)<=0):
        raise ValueError('invalid calibration anchors')
    if np.ptp(x)<1e-6 or np.ptp(1/z)<.10:
        return None
    y=1/z; best=None
    for i,j in combinations(range(len(x)),2):
        if abs(x[j]-x[i])<1e-8: continue
        a=(y[j]-y[i])/(x[j]-x[i]); b=y[i]-a*x[i]
        if a<=0: continue
        err=np.abs(a*x+b-y); mask=err<=inverse_gate
        score=(int(mask.sum()),-float(np.sum(err[mask])))
        if best is None or score>best[0]: best=(score,mask)
    if best is None or best[0][0]<max(4,int(np.ceil(.7*len(x)))):
        return None
    mask=best[1]
    if np.ptp(y[mask])<.10: return None
    a,b=np.linalg.lstsq(np.column_stack((x[mask],np.ones(mask.sum()))),y[mask],rcond=None)[0]
    lo,hi=float(x[mask].min()),float(x[mask].max())
    inv=a*vx+b
    if a<=0 or np.any(inv<=0) or np.any(vx<lo) or np.any(vx>hi): return None
    errors=np.abs(1/inv-vz)
    if np.max(errors)>max_validation_error_m: return None
    return RelativeDepthCalibration(float(a),float(b),lo,hi,float(np.median(errors)),float(np.max(errors)))
