"""Causal joint tracking with explicit measured/predicted output provenance."""
from collections import deque
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class TrackOutput:
    position_m: np.ndarray
    timestamp_s: float
    kind: str  # observation or prediction (never a fresh measurement)
    last_observation_s: float
    source_kind: str


@dataclass
class JointState:
    history: deque
    pending: tuple | None = None


class TemporalTracker:
    """Conservative confirmation on start/reacquisition, bounded extrapolation.

    Input must already be time-aligned to the supplied frame timestamp.
    Output timestamps are frame times, not original sensor exposure times.
    Uses only accepted observations in the velocity history. Unconfirmed samples
    cannot change that history. A coherent pair can reacquire after a jump;
    this is not protection against sustained coherent false detections.
    """
    def __init__(self, *, prediction_horizon=.10, reset_gap=.24, base_gate=.09,
                 speed_limit=3., confirm_gap=.085, confirm_base=.055, horizon_policy=None):
        vals=[prediction_horizon,reset_gap,base_gate,speed_limit,confirm_gap,confirm_base]
        if not np.isfinite(vals).all() or min(vals)<=0 or prediction_horizon>reset_gap:
            raise ValueError('invalid tracker limits')
        self.horizon=prediction_horizon
        self.horizon_policy=horizon_policy
        self.reset_gap=reset_gap
        self.base_gate=base_gate
        self.speed_limit=speed_limit
        self.confirm_gap=confirm_gap
        self.confirm_base=confirm_base
        self.states={}
        self.last_time=None

    def _predict(self,h,t):
        last,p=h[-1]
        if len(h)<2:
            return p.copy()
        v=np.median([(b[1]-a[1])/(b[0]-a[0]) for a,b in zip(h,list(h)[1:])],axis=0)
        speed=np.linalg.norm(v)
        if speed>self.speed_limit: v*=self.speed_limit/speed
        return p+v*(t-last)

    def update(self,t,estimates):
        if not np.isfinite(t) or (self.last_time is not None and t<=self.last_time):
            raise ValueError('nonmonotonic frame')
        # Validate all inputs before modifying state.
        points={}
        for name,e in estimates.items():
            if e is None: continue
            p=np.asarray(e.position_m,dtype=float)
            if p.shape!=(3,) or not np.isfinite(p).all():
                raise ValueError('invalid joint')
            points[name]=(p,e.kind)
        self.last_time=t
        output={}
        for name in sorted(set(self.states)|set(estimates)):
            s=self.states.setdefault(name,JointState(deque(maxlen=4)))
            h=s.history
            if h and t-h[-1][0]>self.reset_gap:
                h.clear()
                s.pending=None
            if s.pending and t-s.pending[0]>self.confirm_gap: s.pending=None
            accepted=False
            if name in points:
                p,kind=points[name]
                if h:
                    dt=t-h[-1][0]
                    pred=self._predict(h,t)
                    # Growth with elapsed time, but capped to avoid accepting
                    # arbitrarily large displacement following a gap.
                    gate=self.base_gate+min(.12,self.speed_limit*dt*.40)
                    accepted=np.linalg.norm(p-pred)<=gate
                if not accepted:
                    if s.pending is not None:
                        pt,pp=s.pending
                        dt=t-pt
                        if 0<dt<=self.confirm_gap and np.linalg.norm(p-pp)<=self.confirm_base+self.speed_limit*dt:
                            # Start clean rather than estimating velocity across a jump.
                            h.clear()
                            h.append((pt,pp.copy()))
                            accepted=True
                    if not accepted: s.pending=(t,p.copy())
                if accepted:
                    h.append((t,p.copy())); s.pending=None
                    output[name]=TrackOutput(p.copy(),t,'observation',t,kind)
                    continue
            horizon=self.horizon if self.horizon_policy is None or not h else min(self.horizon,self.horizon_policy(h))
            if h and t-h[-1][0]<=horizon+1e-9:
                output[name]=TrackOutput(self._predict(h,t),t,'prediction',h[-1][0],'temporal')
            else:
                output[name]=None
        return output
