"""Single-camera, single-person 2D tracking with bounded detector refresh.

Optical-flow samples are propagated image landmarks, not fresh detector outputs.
No body-relative 3D is extrapolated and no metric world pose is claimed.
"""
from dataclasses import dataclass
import numpy as np
from model_inference import check_rgb
from vision import track_flow

@dataclass(frozen=True)
class ImageTrack:
    pixels: np.ndarray    # 33x2; NaN for unavailable landmarks
    valid: np.ndarray
    kind: str            # detector / flow / unavailable
    timestamp_s: float
    detector_age_s: float | None
    reason: str

class HybridPose:
    def __init__(self,detector,*,max_interval=4,max_age_s=.15,min_fraction=.75,confidence=.5,flow=track_flow):
        if not isinstance(max_interval,int) or max_interval<1 or not np.isfinite([max_age_s,min_fraction,confidence]).all() or max_age_s<=0 or not 0<min_fraction<=1 or not 0<=confidence<=1:
            raise ValueError('invalid tracker settings')
        self.detector=detector; self.flow=flow
        self.interval=max_interval; self.max_age=max_age_s; self.min_fraction=min_fraction; self.confidence=confidence
        self.previous=None; self.points=None; self.valid=None; self.last_time=None
        self.last_detection=None; self.frames_since=0; self.initial_count=0
        self.detector_calls=0

    def _detect(self,rgb,t,reason):
        self.detector_calls+=1
        detections=self.detector.infer(rgb)
        self.previous=rgb.copy(); self.frames_since=0
        self.points=np.full((33,2),np.nan); self.valid=np.zeros(33,bool)
        self.last_detection=None; self.initial_count=0
        if detections:
            p=np.asarray(detections[0].pixels,dtype=float)
            if p.shape!=(33,4) or not np.isfinite(p).all(): raise ValueError('invalid detector output')
            valid=(p[:,2]>=self.confidence)&(p[:,3]>=self.confidence)
            valid&=(p[:,0]>=0)&(p[:,0]<rgb.shape[1])&(p[:,1]>=0)&(p[:,1]<rgb.shape[0])
            self.points[valid]=p[valid,:2]; self.valid=valid
            self.initial_count=int(valid.sum())
            if self.initial_count: self.last_detection=t
        kind='detector' if self.initial_count else 'unavailable'
        return ImageTrack(self.points.copy(),self.valid.copy(),kind,t,0. if self.initial_count else None,reason)

    def update(self,rgb,t):
        rgb=check_rgb(rgb)
        if not np.isfinite(t) or (self.last_time is not None and t<=self.last_time): raise ValueError('nonmonotonic timestamp')
        self.last_time=t
        if self.last_detection is None: return self._detect(rgb,t,'acquire')
        if rgb.shape!=self.previous.shape: return self._detect(rgb,t,'shape_change')
        if self.frames_since+1>=self.interval or t-self.last_detection>self.max_age+1e-9:
            return self._detect(rgb,t,'scheduled')
        idx=np.flatnonzero(self.valid)
        q,good=self.flow(self.previous,rgb,self.points[idx])
        q=np.asarray(q); good=np.asarray(good,dtype=bool)
        if q.shape!=(len(idx),2) or good.shape!=(len(idx),): raise ValueError('invalid flow output')
        good &= np.isfinite(q).all(axis=1)&(q[:,0]>=0)&(q[:,0]<rgb.shape[1])&(q[:,1]>=0)&(q[:,1]<rgb.shape[0])
        if good.sum()<max(1,self.initial_count*self.min_fraction):
            return self._detect(rgb,t,'flow_loss')
        self.points[:]=np.nan; self.valid[:]=False
        self.points[idx[good]]=q[good]; self.valid[idx[good]]=True
        self.previous=rgb.copy(); self.frames_since+=1
        return ImageTrack(self.points.copy(),self.valid.copy(),'flow',t,t-self.last_detection,'propagated')
