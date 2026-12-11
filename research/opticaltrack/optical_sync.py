"""Bounded affine clock alignment from shared optical transitions.

Each transition must have a known identity and independently measured
reference time interval, not merely the time a browser requested a draw.
Capture timestamps must be exposure-related local times, not USB arrivals.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog

@dataclass(frozen=True)
class Transition:
    local_lo: float
    local_hi: float
    reference_lo: float
    reference_hi: float

class OpticalClock:
    def __init__(self,events,*,max_drift_ppm=1000.,min_span_s=1.):
        es=list(events)
        a=np.asarray([[e.local_lo,e.local_hi,e.reference_lo,e.reference_hi] for e in es],float)
        if len(es)<4 or a.shape!=(len(es),4) or not np.isfinite(a).all() or np.any(a[:,0]>a[:,1]) or np.any(a[:,2]>a[:,3]) or np.any(a[1:,0]<=a[:-1,1]) or np.any(a[1:,2]<=a[:-1,3]) or not np.isfinite([max_drift_ppm,min_span_s]).all() or not 0<max_drift_ppm<100000 or min_span_s<=0 or a[-1,1]-a[0,0]<min_span_s:
            raise ValueError('invalid or unordered optical transition intervals')
        self.origin=float(a[0,0]); self.ref_origin=float(a[0,2])
        # Solve for drift around 1 and offset in centered coordinates.
        l=a[:,:2]-self.origin; r=a[:,2:]-self.ref_origin
        self.A=np.vstack([np.c_[l[:,0],np.ones(len(l))],np.c_[-l[:,1],-np.ones(len(l))]])
        self.b=np.r_[r[:,1]-l[:,0],l[:,1]-r[:,0]]
        self.bounds=[(-max_drift_ppm*1e-6,max_drift_ppm*1e-6),(None,None)]
        self.span=(float(a[0,0]),float(a[-1,1]))
        if not self._solve([0.,0.]).success:raise ValueError('inconsistent optical timing constraints')
    def _solve(self,c):
        return linprog(c,A_ub=self.A,b_ub=self.b,bounds=self.bounds,method='highs')
    def interval(self,t):
        if not np.isfinite(t) or not self.span[0]<=t<=self.span[1]:raise ValueError('outside calibrated timing span')
        x=t-self.origin;c=np.array([x,1.])
        lo=self._solve(c);hi=self._solve(-c)
        if not lo.success or not hi.success:raise RuntimeError('clock bounds failed')
        return self.ref_origin+x+lo.fun,self.ref_origin+x-hi.fun
    def convert(self,t):
        lo,hi=self.interval(t);return (lo+hi)/2,(hi-lo)/2

def transition_brackets(times,levels,*,threshold=.5,margin=.15,exposure_half_s=0.):
    """Bracket optical state changes between confidently dark/light samples.

    Mixed or ambiguous samples do not supply an edge timestamp. Exposure
    duration widens brackets. No interpolation through unknown rolling shutter.
    """
    t=np.asarray(times,float);v=np.asarray(levels,float)
    if t.ndim!=1 or v.shape!=t.shape or len(t)<2 or not np.isfinite([*t,*v,threshold,margin,exposure_half_s]).all() or np.any(np.diff(t)<=0) or margin<=0 or exposure_half_s<0:raise ValueError('invalid samples')
    last=None;edges=[]
    for ts,z in zip(t,v):
        state=0 if z<=threshold-margin else 1 if z>=threshold+margin else None
        if state is None:continue
        if last is not None and state!=last[1]:
            edges.append((last[0]-exposure_half_s,ts+exposure_half_s,state))
        last=(ts,state)
    return edges

def match_schedule(brackets,reference,*,max_drift_ppm=1000.):
    """Complete, externally identified sequence only; no guessing lost IDs.

    Caller establishes the start event identity. Missing edges/count mismatch
    or polarity mismatch fail closed. Reference entries: (lo,hi,new_state).
    """
    if len(brackets)!=len(reference) or any(a[2]!=b[2] for a,b in zip(brackets,reference)):
        raise ValueError('incomplete or mismatched optical sequence')
    return OpticalClock([Transition(a[0],a[1],b[0],b[1]) for a,b in zip(brackets,reference)],max_drift_ppm=max_drift_ppm)
