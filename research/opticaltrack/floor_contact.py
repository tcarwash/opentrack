"""Conservative foot-contact proxy using calibrated floor geometry.

A near-floor, nearly stationary landmark is not a force measurement. No
center-of-mass, ground reaction force or balance/clinical claim is made.
Only current real observations may establish/maintain the contact anchor.
"""
from collections import deque
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Floor:
    normal: np.ndarray
    offset_m: float
    def __post_init__(self):
        n=np.asarray(self.normal,float)
        if n.shape!=(3,) or not np.isfinite(n).all() or not np.isfinite(self.offset_m):
            raise ValueError('invalid floor')
        length=np.linalg.norm(n)
        if length<1e-8: raise ValueError('zero normal')
        object.__setattr__(self,'normal',n/length)
        object.__setattr__(self,'offset_m',float(self.offset_m)/length)
    def height(self,p):
        return float(np.dot(self.normal,p)+self.offset_m)
    def project(self,p,height=0.):
        p=np.asarray(p,float)
        return p-(self.height(p)-height)*self.normal

@dataclass(frozen=True)
class ContactOutput:
    position_m: np.ndarray
    timestamp_s: float
    contact: bool
    kind: str

class ContactTracker:
    """Optional per-landmark stabilization; not a whole-body IK solver.

    Calibrated landmark height above floor is required (e.g. toe proxy
    sits above sole). Hysteresis uses unmodified observations; no recursive
    corrected-position feedback. Missing observations release immediately.
    """
    def __init__(self,floor,*,landmark_height_m=.025,confirm_frames=4,
                 enter_height_m=.035,exit_height_m=.065,
                 enter_radius_m=.045,exit_radius_m=.065,
                 max_gap_s=.08,max_shift_m=.045,strength=.8):
        vals=[landmark_height_m,enter_height_m,exit_height_m,enter_radius_m,
              exit_radius_m,max_gap_s,max_shift_m,strength]
        if (not np.isfinite(vals).all() or landmark_height_m<0 or min(vals[1:])<=0
            or not 0<strength<=1 or enter_height_m>=exit_height_m or enter_radius_m>=exit_radius_m
            or not isinstance(confirm_frames,int) or not 3<=confirm_frames<=30):
            raise ValueError('invalid contact limits')
        self.floor=floor; self.height=landmark_height_m
        self.history=deque(maxlen=confirm_frames)
        self.eh=enter_height_m; self.xh=exit_height_m
        self.er=enter_radius_m; self.xr=exit_radius_m
        self.gap=max_gap_s; self.shift=max_shift_m; self.strength=strength
        self.anchor=None; self.last=None

    def reset(self):
        self.history.clear(); self.anchor=None

    def update(self,t,position,*,supported=True):
        if not np.isfinite(t) or (self.last is not None and t<=self.last): raise ValueError('nonmonotonic time')
        p=None if position is None else np.asarray(position,float)
        if p is not None and (p.shape!=(3,) or not np.isfinite(p).all()): raise ValueError('invalid position')
        if self.last is not None and t-self.last>self.gap: self.reset()
        self.last=t
        if p is None or not supported:
            self.reset()
            return None if p is None else ContactOutput(p.copy(),t,False,'unchanged')
        h=abs(self.floor.height(p)-self.height)
        flat=self.floor.project(p,self.height)
        if self.anchor is not None:
            if h>self.xh or np.linalg.norm(flat-self.anchor)>self.xr:
                self.reset()
        if h<=self.eh: self.history.append(flat.copy())
        else: self.history.clear()
        if self.anchor is None and len(self.history)==self.history.maxlen:
            pts=np.asarray(self.history); center=np.median(pts,axis=0)
            center=self.floor.project(center,self.height)
            if np.max(np.linalg.norm(pts-center,axis=1))<=self.er:
                self.anchor=center
        if self.anchor is None:
            return ContactOutput(p.copy(),t,False,'unchanged')
        delta=self.anchor-p
        if np.linalg.norm(delta)>self.shift:
            self.reset()
            return ContactOutput(p.copy(),t,False,'unchanged')
        return ContactOutput(p+self.strength*delta,t,True,'contact_constrained')
