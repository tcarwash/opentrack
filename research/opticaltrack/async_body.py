"""Latest-frame multi-body preview with bounded, checked 2D propagation.
Delayed 3D is a separately labeled anchor snapshot, not current 3D tracking.
"""
from collections import deque
from copy import deepcopy
import time
import numpy as np
from async_inference import LatestInference
from body_continuity import TORSO
from verified_pose import checked_flow

class BodyWorker:
    def __init__(self,body):self.body=body
    def infer(self,rgb):
        # Association inside this worker uses processing-start monotonic time.
        return self.body.update(rgb,time.monotonic())

class AsyncBody:
    def __init__(self,worker,*,max_age=.22,max_gap=.10,flow=checked_flow):
        self.worker=worker;self.max_age=max_age;self.max_gap=max_gap;self.flow=flow
        self.history=deque(maxlen=10);self.last=None;self.consumed=0;self.anchor=None;self.rows=[]
        self.accepted=0;self.rejected=0
        self.recovery_attempts=None;self.recovery_accepted=None
    def close(self):self.worker.close()
    def propagate(self,rows,frames):
        rows=deepcopy(rows)
        for (_,ta,a),(_,tb,b) in zip(frames,frames[1:]):
            if tb-ta>self.max_gap or a.shape!=b.shape:return []
            out=[]
            for row in rows:
                names=list(row['landmarks'])
                if not names:continue
                p=np.asarray([row['landmarks'][k] for k in names],float)
                q,v=self.flow(a,b,p);q=np.asarray(q);v=np.asarray(v,bool).copy()
                if q.shape!=p.shape or v.shape!=(len(p),):raise ValueError('invalid flow result')
                v &= np.isfinite(q).all(axis=1)&(q[:,0]>=0)&(q[:,0]<b.shape[1])&(q[:,1]>=0)&(q[:,1]<b.shape[0])
                points={k:x.tolist() for k,x,ok in zip(names,q,v) if ok}
                if len(points)<max(4,.6*row['anchor_count']) or len(set(TORSO)&points.keys())<2:continue
                xy=np.asarray(list(points.values()))
                row['landmarks']=points;row['box']=np.r_[xy.min(axis=0),xy.max(axis=0)].tolist()
                row['kind']='flow';out.append(row)
            rows=out
        return rows
    def update(self,rgb,t):
        if not np.isfinite(t) or (self.last is not None and t<=self.last):raise ValueError('invalid time')
        if self.history and (t-self.last>self.max_gap or rgb.shape!=self.history[-1][2].shape):
            self.history.clear();self.rows=[];self.anchor=None
        self.last=t
        seq=self.worker.submit(rgb,t);self.history.append((seq,t,rgb.copy()))
        if self.anchor is not None:
            if t-self.anchor>self.max_age:self.rows=[];self.anchor=None
            elif len(self.history)>1:self.rows=self.propagate(self.rows,list(self.history)[-2:])
        result=self.worker.poll(after_sequence=self.consumed,now_capture_s=t,max_age_s=10.)
        if result is not None:
            self.consumed=result.sequence
            frames=list(self.history)
            idx=next((i for i,f in enumerate(frames) if f[0]==result.sequence and f[1]==result.capture_s),None)
            if result.error or idx is None or not 0<=t-result.capture_s<=self.max_age:
                self.rejected+=1
            else:
                # Fresh empty detection invalidates old track; do not silently keep it.
                rows=deepcopy(result.value or [])
                for row in rows:
                    row['anchor_count']=len(row['landmarks'])
                    row['relative_body_delayed']=row.pop('relative_body',{})
                self.rows=self.propagate(rows,frames[idx:]);self.anchor=result.capture_s
                self.accepted+=1
        out=deepcopy(self.rows)
        for row in out:
            row['detector_age_s']=t-self.anchor
            if row['detector_age_s']>1e-9:
                row['kind']='flow'
                row['relative_body']={}
            else:row['relative_body']=row['relative_body_delayed']
        return out
