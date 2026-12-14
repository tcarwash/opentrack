"""Automatic, diversity-gated stationary stereo calibration observations."""
import numpy as np

def delta(a,b,minimum=4):
    ids=set(a)&set(b)
    if len(ids)<minimum:return None
    return float(np.sqrt(np.mean([np.sum((a[k]-b[k])**2) for k in ids])))

class PoseCapture:
    def __init__(self,minimum,*,hold=.5,tolerance=3.,max_gap=.65):
        self.minimum=minimum;self.hold=hold;self.tolerance=tolerance;self.max_gap=max_gap
        self.views=[];self.anchor=None;self.since=None;self.last=None;self.count=0
        self.best=None;self.progress=0.;self.status='Show board to both cameras'
    def reset(self):
        self.anchor=None;self.since=None;self.last=None;self.count=0;self.best=None;self.progress=0.
    def duplicate(self,pair):
        for old in self.views:
            ds=[delta(x,y) for x,y in zip(pair,old)]
            if all(d is not None and d<12 for d in ds):return True
        return False
    def update(self,pair,t):
        ids=set(pair[0])&set(pair[1])
        if len(ids)<self.minimum:
            # A short decode dropout is not evidence of motion or stability.
            if self.last is not None and t-self.last>self.max_gap:self.reset()
            self.status=f'Show both cameras: {len(ids)}/{self.minimum} shared'
            self.progress=0.
            return False
        if self.duplicate(pair):
            self.reset();self.status='Already captured - move or tilt board';return False
        if self.last is not None and (t<=self.last or t-self.last>self.max_gap):self.reset()
        ds=[delta(x,y) for x,y in zip(pair,self.anchor)] if self.anchor is not None else [None]
        if any(d is None or d>self.tolerance for d in ds):
            self.reset();self.anchor=pair;self.since=t
        self.last=t;self.count+=1
        if self.best is None or len(ids)>len(set(self.best[0])&set(self.best[1])):self.best=pair
        self.progress=min(1.,(t-self.since)/self.hold)
        ready=self.count>=3 and self.progress>=1.
        self.status='READY' if ready else f'Hold still {self.progress:.0%} ({self.count} frames)'
        return ready
    def capture(self):
        if self.best is None or self.status!='READY' or len(self.views)>=48:return False
        self.views.append(self.best);self.reset();self.status='Captured - move or tilt board';return True
