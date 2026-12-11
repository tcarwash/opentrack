"""Bounded asynchronous image tracking; no metric pose or person association.

Delayed neural landmarks are carried forward through exact buffered frames.
A missing source frame, time gap, shape change, or insufficient flow support
invalidates the catch-up. Flow output remains propagated, not a new detection.
"""
from collections import deque
from dataclasses import dataclass
import numpy as np
from hybrid_pose import ImageTrack
from model_inference import check_rgb
from verified_pose import checked_flow

@dataclass(frozen=True)
class BufferedFrame:
    sequence: int
    capture_s: float
    rgb: np.ndarray

class AsyncPose:
    def __init__(self,worker,*,max_frames=8,max_age_s=.18,max_gap_s=.075,
                 min_fraction=.6,min_points=6,gate_px=14.,flow=checked_flow):
        if (not isinstance(max_frames,int) or not 2<=max_frames<=32 or
            not isinstance(min_points,int) or not 1<=min_points<=33 or
            not np.isfinite([max_age_s,max_gap_s,min_fraction,gate_px]).all() or
            min(max_age_s,max_gap_s,min_fraction,gate_px)<=0 or min_fraction>1):
            raise ValueError('invalid tracking limits')
        self.worker=worker; self.history=deque(maxlen=max_frames)
        self.max_age=max_age_s; self.max_gap=max_gap_s
        self.min_fraction=min_fraction; self.min_points=min_points; self.gate=gate_px
        self.flow=flow; self.last_time=None; self.last_sequence=0
        self.points=np.full((33,2),np.nan); self.valid=np.zeros(33,bool)
        self.anchor_s=None; self.anchor_count=0; self.confirmed=False
        self.accepted_results=0; self.rejected_results=0

    def _reset(self):
        self.points[:]=np.nan; self.valid[:]=False
        self.anchor_s=None; self.anchor_count=0; self.confirmed=False

    def _propagate(self,frames,points,valid,anchor_count):
        p=points.copy(); v=valid.copy()
        for a,b in zip(frames,frames[1:]):
            if b.capture_s-a.capture_s>self.max_gap or a.rgb.shape!=b.rgb.shape:
                return None
            idx=np.flatnonzero(v)
            if not len(idx): return None
            q,g=self.flow(a.rgb,b.rgb,p[idx]); q=np.asarray(q); g=np.asarray(g,bool)
            if q.shape!=(len(idx),2) or g.shape!=(len(idx),): raise ValueError('invalid flow')
            g &= (np.isfinite(q).all(axis=1)&(q[:,0]>=0)&(q[:,0]<b.rgb.shape[1])&
                  (q[:,1]>=0)&(q[:,1]<b.rgb.shape[0]))
            p[:]=np.nan; v[:]=False
            p[idx[g]]=q[g]; v[idx[g]]=True
            if v.sum()<max(self.min_points,anchor_count*self.min_fraction): return None
        return p,v

    def _catch_up(self,result,t):
        if result.error or not result.value or not 0<=t-result.capture_s<=self.max_age+1e-9:
            return None
        frames=list(self.history)
        i=next((i for i,f in enumerate(frames)
                if f.sequence==result.sequence and f.capture_s==result.capture_s),None)
        if i is None: return None
        a=np.asarray(result.value[0].pixels,float)
        if a.shape!=(33,4) or not np.isfinite(a).all(): return None
        h,w=frames[i].rgb.shape[:2]
        valid=(a[:,2]>=.5)&(a[:,3]>=.5)&(a[:,0]>=0)&(a[:,0]<w)&(a[:,1]>=0)&(a[:,1]<h)
        n=int(valid.sum())
        if n<self.min_points: return None
        p=a[:,:2].copy(); p[~valid]=np.nan
        r=self._propagate(frames[i:],p,valid,n)
        return None if r is None else (*r,n)

    def update(self,rgb,t):
        rgb=check_rgb(rgb)
        if not np.isfinite(t) or (self.last_time is not None and t<=self.last_time):
            raise ValueError('nonmonotonic timestamp')
        if self.history and (t-self.last_time>self.max_gap or rgb.shape!=self.history[-1].rgb.shape):
            self.history.clear(); self._reset()
        self.last_time=t
        seq=self.worker.submit(rgb,t)
        self.history.append(BufferedFrame(seq,t,rgb.copy()))
        if self.anchor_s is not None:
            if t-self.anchor_s>self.max_age+1e-9 or len(self.history)<2:
                self._reset()
            else:
                r=self._propagate(list(self.history)[-2:],self.points,self.valid,self.anchor_count)
                if r is None: self._reset()
                else: self.points,self.valid=r
        # Poll all recent results, including stale ones, so each is consumed once.
        result=self.worker.poll(after_sequence=self.last_sequence,now_capture_s=t,max_age_s=10.)
        reason='propagated'
        if result is not None:
            self.last_sequence=result.sequence
            caught=self._catch_up(result,t)
            if caught is None:
                self.rejected_results+=1
                reason='rejected_result'
                # Explicit no-person result invalidates an earlier track.
                if not result.error and not result.value: self._reset()
            else:
                p,v,n=caught
                agreement=v&self.valid
                agreement &= np.linalg.norm(p-self.points,axis=1)<=self.gate
                enough=agreement.sum()>=max(self.min_points,n*self.min_fraction)
                if self.anchor_s is not None and enough:
                    # Cross-check propagated old track against the new result.
                    v=agreement; p[~v]=np.nan
                    self.confirmed=True
                    self.accepted_results+=1
                    reason='corroborated_result'
                else:
                    self.confirmed=False
                    reason='pending_confirmation'
                self.points=p; self.valid=v; self.anchor_count=n
                self.anchor_s=result.capture_s
        if not self.confirmed or self.anchor_s is None:
            return ImageTrack(np.full((33,2),np.nan),np.zeros(33,bool),'unavailable',t,None,reason)
        return ImageTrack(self.points.copy(),self.valid.copy(),'flow',t,t-self.anchor_s,reason)
