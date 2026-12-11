"""Bounded timestamp matching for pre-mapped camera exposure clocks.

No host-arrival-to-exposure inference. The caller supplies a clock map from
independent timing anchors and its uncertainty; matching rejects uncertain
pairs rather than pretending timestamps are exact.
"""
from dataclasses import dataclass
from collections import deque
import numpy as np

@dataclass(frozen=True)
class ClockMap:
    scale: float=1.
    offset_s: float=0.
    uncertainty_s: float=0.
    def __post_init__(self):
        if not np.isfinite([self.scale,self.offset_s,self.uncertainty_s]).all() or self.scale<=0 or self.uncertainty_s<0:
            raise ValueError('invalid clock map')
    def convert(self,t):
        if not np.isfinite(t): raise ValueError('invalid timestamp')
        return self.scale*t+self.offset_s

def fit_clock(local,reference,*,max_residual_s=.002,min_span_s=1.):
    a,b=np.asarray(local,float),np.asarray(reference,float)
    if (a.ndim!=1 or a.shape!=b.shape or len(a)<4 or not np.isfinite(a).all() or
        not np.isfinite(b).all() or np.any(np.diff(a)<=0) or np.any(np.diff(b)<=0) or
        not np.isfinite([max_residual_s,min_span_s]).all() or min(max_residual_s,min_span_s)<=0 or
        np.ptp(a)<min_span_s):
        raise ValueError('invalid timing anchors')
    scale=float(np.dot(a-a.mean(),b-b.mean())/np.sum((a-a.mean())**2))
    offset=float(b.mean()-scale*a.mean())
    residual=float(np.max(np.abs(b-(scale*a+offset))))
    if residual>max_residual_s: raise ValueError('inconsistent timing anchors')
    return ClockMap(scale,offset,max_residual_s)

@dataclass(frozen=True)
class TimedFrame:
    camera_id: str
    sequence: int
    capture_s: float
    payload: object
    uncertainty_s: float=0.

class Matcher:
    """Anchor-driven, consume-once matching. Caller controls anchor cadence.

    Match each secondary camera's nearest timestamp within the pairwise
    worst-case skew budget. Enforce the full group span too. No reuse.
    """
    def __init__(self,camera_ids,*,max_skew_s=.012,max_frames=8):
        ids=tuple(camera_ids)
        if not ids or len(ids)!=len(set(ids)) or not isinstance(max_frames,int) or not 1<=max_frames<=128 or not np.isfinite(max_skew_s) or max_skew_s<=0:
            raise ValueError('invalid matcher')
        self.queues={i:deque(maxlen=max_frames) for i in ids}
        self.last={}; self.skew=max_skew_s; self.last_anchor=None
    def push(self,frame):
        if (frame.camera_id not in self.queues or type(frame.sequence) is not int or frame.sequence<0 or
            not np.isfinite([frame.capture_s,frame.uncertainty_s]).all() or frame.uncertainty_s<0):
            raise ValueError('invalid frame')
        old=self.last.get(frame.camera_id)
        if old is not None and (frame.sequence<=old.sequence or frame.capture_s<=old.capture_s):
            raise ValueError('nonmonotonic frame')
        self.last[frame.camera_id]=frame
        self.queues[frame.camera_id].append(frame)
    def match(self,anchor_id):
        if anchor_id not in self.queues: raise ValueError('unknown anchor')
        q=self.queues[anchor_id]
        if not q: return None
        anchor=q.popleft()
        if self.last_anchor is not None and anchor.capture_s<=self.last_anchor:
            raise ValueError('nonmonotonic anchor')
        self.last_anchor=anchor.capture_s
        group=[anchor]
        for cid,queue in self.queues.items():
            if cid==anchor_id: continue
            while queue and queue[0].capture_s<anchor.capture_s-self.skew:
                queue.popleft()
            options=sorted(queue,key=lambda f:(abs(f.capture_s-anchor.capture_s),f.sequence))
            chosen=None
            for f in options:
                if all(abs(f.capture_s-g.capture_s)+f.uncertainty_s+g.uncertainty_s<=self.skew+1e-12 for g in group):
                    chosen=f; break
            if chosen is not None:
                while queue and queue[0].sequence<=chosen.sequence: queue.popleft()
                group.append(chosen)
        return anchor.capture_s,tuple(group)
