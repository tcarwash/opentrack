"""Monocular relative head translation in arbitrary face-model units.

A calibrated focal length and personalized scale are not available by default.
The optional pivot is a geometric hypothesis, not a measured neck joint.
"""
import math
import numpy as np
from head_motion import rotation

DEFAULT_PIVOT=np.array([0.,0.,65.])

def pivot_position(pose,pivot=DEFAULT_PIVOT):
    t=np.asarray(pose['translation_model'],float);p=np.asarray(pivot,float)
    r=rotation(pose['R'])
    if t.shape!=(3,) or p.shape!=(3,) or not np.isfinite(t).all() or not np.isfinite(p).all() or t[2]<=0:
        raise ValueError('invalid model translation')
    return t+r.apply(p)

def relative_position(position,neutral):
    p=np.asarray(position,float);n=np.asarray(neutral,float)
    if p.shape!=(3,) or n.shape!=(3,) or not np.isfinite(p).all() or not np.isfinite(n).all() or n[2]<=0:
        raise ValueError('invalid reference')
    return (p-n)/n[2]

class TranslationMotion:
    def __init__(self,*,cutoff_hz=3.,max_gap_s=.15):
        if not np.isfinite([cutoff_hz,max_gap_s]).all() or cutoff_hz<=0 or max_gap_s<=0:raise ValueError('invalid filter')
        self.cutoff=cutoff_hz;self.gap=max_gap_s;self.last=None;self.filtered=None;self.epoch=None
    def update(self,t,pose,epoch):
        if not np.isfinite(t) or (self.last is not None and t<=self.last):raise ValueError('invalid time')
        dt=None if self.last is None else t-self.last
        if self.epoch!=epoch or (dt is not None and dt>self.gap):self.filtered=None
        self.last=t;self.epoch=epoch
        if pose is None:self.filtered=None;return None
        p=pivot_position(pose)
        if p[2]<=0:return None
        if self.filtered is None:self.filtered=p.copy()
        else:
            a=1-math.exp(-2*math.pi*self.cutoff*dt)
            self.filtered+=a*(p-self.filtered)
        return {'face_origin':list(pose['translation_model']),'raw':p.tolist(),'filtered':self.filtered.tolist(),
                'pivot_model':DEFAULT_PIVOT.tolist(),'kind':'inferred_relative_model_translation','metric':False}
