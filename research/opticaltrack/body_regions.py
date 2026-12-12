"""Bounded reuse of a pose ROI; each result still comes from fresh neural inference."""
import time
import numpy as np
from body_continuity import TORSO,torso_cost
from body_live import convert

class RegionBodyDetector:
    def __init__(self,model,*,interval=3,max_age=.35,clock=time.monotonic):
        if type(interval) is not int or not 2<=interval<=5 or not 0<max_age<=.5:
            raise ValueError('invalid region reuse settings')
        self.model=model;self.interval=interval;self.max_age=max_age;self.clock=clock
        self.previous=[];self.shape=None;self.last_full=None;self.steps=0
        self.full_calls=0;self.reuse_calls=0;self.reuse_accepted=0;self.diagnostics={}
    def _remember(self,poses,regions,w,h):
        self.previous=[]
        for p,r in zip(poses,regions):
            d=convert(p,w,h)
            if d is not None and np.asarray(r).shape==(13,) and np.isfinite(r).all():
                self.previous.append((d,np.asarray(r,float).copy()))
    def _full(self,rgb,now,fallback=False):
        self.full_calls+=1;self.last_full=now;self.steps=0
        poses=self.model.infer(rgb)
        self._remember(poses,self.model.accepted_regions,rgb.shape[1],rgb.shape[0])
        self._stats('full_fallback' if fallback else 'full')
        return poses
    def _stats(self,mode):
        self.diagnostics={**self.model.diagnostics,'region_mode':mode,'full_calls':self.full_calls,
                          'reuse_calls':self.reuse_calls,'reuse_accepted':self.reuse_accepted}
    def infer(self,rgb):
        import cv2
        now=self.clock();h,w=rgb.shape[:2]
        if (self.shape!=rgb.shape or not self.previous or self.last_full is None or
            now-self.last_full>self.max_age or self.steps>=self.interval-1):
            self.shape=rgb.shape
            return self._full(rgb,now)
        self.steps+=1;self.reuse_calls+=1
        old=self.previous
        poses=self.model.infer_regions(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[r for _,r in old])
        candidates=[convert(p,w,h) for p in poses]
        # Require every previous region to have a current, unambiguous torso.
        # Otherwise reacquire globally. Never let region reuse hide a loss.
        if len(candidates)!=len(old) or any(d is None for d in candidates):
            return self._full(rgb,now,True)
        costs=np.asarray([[torso_cost(a,b) for b in candidates] for a,_ in old])
        assigned=[]
        for i in range(len(old)):
            order=np.argsort(costs[i]);j=int(order[0]);col=np.argsort(costs[:,j])
            if (not np.isfinite(costs[i,j]) or costs[i,j]>.20 or j in assigned or col[0]!=i or
                (len(order)>1 and costs[i,order[1]]-costs[i,j]<.10) or
                (len(col)>1 and costs[col[1],j]-costs[i,j]<.10)):
                return self._full(rgb,now,True)
            assigned.append(j)
        updated=[]
        for i,j in enumerate(assigned):
            a,r=old[i];b=candidates[j]
            common=[k for k in TORSO if k in a.points and k in b.points]
            shift=np.median([np.asarray(b.points[k])-a.points[k] for k in common],axis=0)
            q=r.copy();q[:12]= (q[:12].reshape(6,2)+shift).ravel()
            # Bound translated crop to avoid pathological upstream padding.
            center=q[4:6];radius=np.linalg.norm(q[6:8]-center)
            if not 20<=radius<=2*max(w,h) or np.any(center<[-w,-h]) or np.any(center>[2*w,2*h]):
                return self._full(rgb,now,True)
            updated.append((b,q))
        self.previous=updated;self.reuse_accepted+=1;self._stats('reused')
        return poses
