"""Optional learned reliability adapter; never upgrades inference into measurement.

Features use only present/past estimates. Scores are experimental, not calibrated
probabilities or covariance. No runtime inference dependency beyond NumPy.
"""
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

FEATURES=('log_support','is_depth','history_count','history_age_s',
          'median_innovation_m','velocity_innovation_m','neighbor_motion_residual_m')


class FeatureHistory:
    def __init__(self):
        self.history={}
        self.last_time=None

    def update(self, t, estimates):
        if not np.isfinite(t) or (self.last_time is not None and t<=self.last_time):
            raise ValueError('nonmonotonic frame time')
        self.last_time=t
        current={n:e for n,e in estimates.items() if e is not None}
        delta={}
        features={}
        for n,e in current.items():
            p=np.asarray(e.position_m)
            if p.shape!=(3,) or not np.isfinite(p).all():
                raise ValueError('invalid position')
            h=self.history.setdefault(n,deque(maxlen=5))
            while h and t-h[0][0]>.25:
                h.popleft()
            if h:
                dt=t-h[-1][0]
                delta[n]=p-h[-1][1]
                med=np.median([q for _,q in h],axis=0)
                predicted=h[-1][1]
                if len(h)>=2:
                    # Robust per-coordinate velocity over recent intervals.
                    v=np.median([(b[1]-a[1])/(b[0]-a[0]) for a,b in zip(h,list(h)[1:])],axis=0)
                    speed=np.linalg.norm(v)
                    if speed>4: v=v*4/speed
                    predicted=predicted+v*dt
                features[n]=[np.log1p(len(e.camera_ids)),float(e.kind=='depth'),len(h),dt,
                             np.linalg.norm(p-med),np.linalg.norm(p-predicted),0.]
            else:
                features[n]=[np.log1p(len(e.camera_ids)),float(e.kind=='depth'),0,0.,0.,0.,0.]
        # Shared body translation can explain some apparent motion. This is
        # not a rigid-body assumption: limbs can move independently.
        for n in delta:
            others=[v for k,v in delta.items() if k!=n and features[k][3]<=.07]
            if len(others)>=3 and features[n][3]<=.07:
                features[n][-1]=np.linalg.norm(delta[n]-np.median(others,axis=0))
        for n,e in current.items():
            self.history[n].append((t,np.array(e.position_m,copy=True)))
        return {n:np.asarray(f,dtype=float) for n,f in features.items()}


@dataclass
class ReliabilityModel:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: float
    threshold: float=.5

    def __post_init__(self):
        self.mean,self.scale,self.weights=(np.asarray(a,dtype=float) for a in (self.mean,self.scale,self.weights))
        if (any(a.shape!=(len(FEATURES),) or not np.isfinite(a).all() for a in (self.mean,self.scale,self.weights))
                or np.any(self.scale<=0) or not np.isfinite([self.bias,self.threshold]).all()
                or not 0<=self.threshold<=1):
            raise ValueError('invalid model')

    def score(self,x):
        x=np.asarray(x,dtype=float)
        if x.ndim==0 or x.shape[-1]!=len(FEATURES) or not np.isfinite(x).all():
            raise ValueError('invalid feature input')
        logits=np.clip(((x-self.mean)/self.scale)@self.weights+self.bias,-40,40)
        return 1/(1+np.exp(-logits))

    def accepts(self,x):
        return self.score(x)<self.threshold

    def save(self,path):
        Path(path).write_text(json.dumps({'version':1,'features':list(FEATURES),'mean':self.mean.tolist(),
            'scale':self.scale.tolist(),'weights':self.weights.tolist(),'bias':float(self.bias),
            'threshold':self.threshold},indent=2)+'\n')

    @classmethod
    def load(cls,path):
        d=json.loads(Path(path).read_text())
        if d['version']!=1 or d['features']!=list(FEATURES):
            raise ValueError('incompatible model')
        return cls(d['mean'],d['scale'],d['weights'],d['bias'],d['threshold'])


def train(x,y,steps=600):
    x=np.asarray(x,dtype=float); y=np.asarray(y,dtype=float)
    if (x.ndim!=2 or x.shape[1]!=len(FEATURES) or y.shape!=(len(x),) or
            not np.isfinite(x).all() or not np.isin(y,[0,1]).all() or len(np.unique(y))!=2):
        raise ValueError('invalid training data or missing class')
    mean=x.mean(axis=0); scale=np.maximum(x.std(axis=0),1e-6); z=(x-mean)/scale
    w=np.zeros(z.shape[1]); b=0.
    # Class balancing targets rare gross errors rather than raw accuracy.
    importance=np.where(y==1,.5/y.mean(),.5/(1-y.mean()))
    for _ in range(steps):
        p=1/(1+np.exp(-np.clip(z@w+b,-40,40)))
        d=(p-y)*importance
        w-=.05*((z.T@d)/len(y)+.01*w)
        b-=.05*d.mean()
    return ReliabilityModel(mean,scale,w,b)


def hand_gate(x):
    """Comparison baseline: permit cold start, reject large extrapolation residual."""
    x=np.asarray(x)
    return (x[...,2]<2)|(x[...,5]<.18)
