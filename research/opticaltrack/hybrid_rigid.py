"""Bounded feature/flow rigid pose tracking. Flow is not an independent detection."""
from dataclasses import dataclass
import numpy as np
from verified_pose import checked_flow
from segment_frames import rotation_distance

@dataclass(frozen=True)
class RigidTrack:
    pose: object
    capture_s: float
    kind: str
    anchor_age_s: float

class HybridRigid:
    def __init__(self,model,camera,*,interval=4,max_age_s=.12,max_points=160,flow=checked_flow):
        if type(interval) is not int or not 1<=interval<=10 or not np.isfinite(max_age_s) or not 0<max_age_s<=.3 or type(max_points) is not int or not 24<=max_points<=400:raise ValueError('invalid limits')
        self.flow=flow;self.model=model;self.camera=camera;self.interval=interval;self.age=max_age_s;self.cap=max_points
        self.last=None;self.prev=None;self.idx=None;self.pixels=None;self.anchor=None;self.steps=0;self.calls=0
    def _clear(self):
        self.prev=None;self.idx=None;self.pixels=None;self.anchor=None;self.steps=0
    def _detect(self,rgb):
        self.calls+=1
        m=self.model.match(self.camera,rgb)
        return self.model.solve(self.camera,*m) if m is not None else None
    def _save(self,rgb,result):
        _,idx,pixels=result
        # Keep a balanced bounded subset from visible surfaces.
        surfaces=np.unique(self.model.ids[idx]);quota=max(1,self.cap//len(surfaces))
        sel=np.concatenate([np.flatnonzero(self.model.ids[idx]==s)[:quota] for s in surfaces])
        self.prev=rgb.copy();self.idx=idx[sel];self.pixels=pixels[sel]
    def update(self,rgb,t):
        if rgb.shape!=(self.camera.height,self.camera.width,3) or rgb.dtype!=np.uint8 or not np.isfinite(t) or (self.last is not None and t<=self.last):raise ValueError('invalid frame or timestamp')
        if self.last is not None and t-self.last>.075:self._clear()
        self.last=t
        flow=None
        if self.prev is not None and t-self.anchor<=self.age+1e-9:
            q,g=self.flow(self.prev,rgb,self.pixels)
            if g.sum()>=max(12,.5*len(g)):
                flow=self.model.solve(self.camera,self.idx[g],q[g])
        refresh=flow is None or self.steps+1>=self.interval
        if refresh:
            fresh=self._detect(rgb)
            if fresh is None:
                self._clear();return None
            if flow is not None:
                a,b=flow[0],fresh[0]
                if np.linalg.norm(a.position_m-b.position_m)>.035 or rotation_distance(a.rotation,b.rotation)>np.radians(5):
                    self._clear();return None
            self._save(rgb,fresh);self.anchor=t;self.steps=0
            return RigidTrack(fresh[0],t,'texture_detection',0.)
        self._save(rgb,flow);self.steps+=1
        return RigidTrack(flow[0],t,'texture_flow',t-self.anchor)
