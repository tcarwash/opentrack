"""Experimental adaptive recognition policies for known-texture rigid objects."""
import numpy as np
from fast_features import CroppedHybrid,search_region

class AdaptiveHybrid(CroppedHybrid):
    """Use a bounded image-space velocity hint and shorter refresh intervals.

    A search prediction changes only where recognition is attempted, never
    the reported pose. A failed crop always falls back to full-image matching.
    """
    def __init__(self,model,camera,**kwargs):
        super().__init__(model,camera,**kwargs)
        self.base_interval=self.interval;self.delta=np.zeros(2);self.last_center=None
        self.support=0;self.shortened=0
    def _clear(self):
        super()._clear();self.delta=np.zeros(2);self.last_center=None;self.support=0
    def _save(self,rgb,result):
        before=len(self.idx) if self.idx is not None else 0
        super()._save(rgb,result)
        center=np.median(self.pixels,axis=0)
        if self.last_center is not None:
            d=center-self.last_center
            self.delta=np.clip(d,-40,40)
        self.last_center=center
        self.support=len(self.idx)/max(1,before) if before else 1.
    def update(self,rgb,t):
        motion=float(np.linalg.norm(self.delta))
        self.interval=min(self.base_interval,2) if motion>12 or self.support<.65 else self.base_interval
        if self.interval<self.base_interval:self.shortened+=1
        return super().update(rgb,t)
    def _detect(self,rgb):
        self.calls+=1
        roi=None
        if self.pixels is not None and (self.calls-1)%self.global_every:
            roi=search_region(self.pixels+self.delta,self.camera.width,self.camera.height,
                              self.margin+min(40.,float(np.linalg.norm(self.delta))))
        if roi is not None:
            self.cropped_calls+=1
            m=self.model.match(self.camera,rgb,roi=roi)
            r=self.model.solve(self.camera,*m) if m is not None else None
            if r is not None:return r
            self.fallbacks+=1
        self.global_calls+=1
        m=self.model.match(self.camera,rgb)
        return self.model.solve(self.camera,*m) if m is not None else None

class RegionRecognizer:
    """Worker-owned crop hint for asynchronous recognition.

    Previous recognition coordinates are not a current pose. Full search
    occurs periodically or immediately after failed regional recognition.
    """
    def __init__(self,model,camera,*,global_every=4,margin=64):
        if type(global_every) is not int or not 1<=global_every<=20 or not np.isfinite(margin) or margin<0:raise ValueError('invalid region policy')
        self.model=model;self.camera=camera;self.every=global_every;self.margin=margin
        self.points=None;self.calls=0;self.crops=0;self.globals=0;self.fallbacks=0
    def infer(self,rgb):
        roi=None if self.points is None or self.calls%self.every==0 else search_region(self.points,self.camera.width,self.camera.height,self.margin)
        self.calls+=1
        result=None
        if roi is not None:
            self.crops+=1
            m=self.model.match(self.camera,rgb,roi=roi)
            result=self.model.solve(self.camera,*m) if m is not None else None
            if result is None:self.fallbacks+=1
        if result is None:
            self.globals+=1
            m=self.model.match(self.camera,rgb)
            result=self.model.solve(self.camera,*m) if m is not None else None
        self.points=None if result is None else result[2].copy()
        return result
