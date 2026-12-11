"""Causal lightweight learned motion profile selector.

Experimental per-joint prediction, not a measurement. The selector learns from
past observations only at inference; offline labels use future synthetic truth.
"""
from collections import deque
from dataclasses import dataclass
import numpy as np

PROFILES=('hold','velocity','acceleration')
HORIZON=.06666666666666667

def candidates(history,horizon=HORIZON):
    if not np.isfinite(horizon) or not 0<horizon<=.1: raise ValueError('invalid horizon')
    if len(history)<3: return None
    t=np.asarray([a for a,_ in history],float)
    p=np.asarray([b for _,b in history],float)
    if p.shape!=(len(t),3) or not np.isfinite(p).all() or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('invalid history')
    if t[-1]-t[-2]>.085 or t[-2]-t[-3]>.085: return None
    v=np.diff(p,axis=0)/np.diff(t)[:,None]
    last=v[-1]; robust=np.median(v,axis=0)
    accel=(v[-1]-v[-2])/((t[-1]-t[-3])/2)
    def clamp(a,maxnorm):
        return a*min(1.,maxnorm/max(np.linalg.norm(a),1e-9))
    vel=clamp(robust,4.)
    acc=clamp(accel,12.)
    spread=float(np.median(np.linalg.norm(v-robust,axis=1)))
    features=np.array([np.linalg.norm(robust),np.linalg.norm(last),spread,np.linalg.norm(accel),
                      np.linalg.norm(last-robust),t[-1]-t[-2],horizon])
    return features,np.array([p[-1],p[-1]+vel*horizon,p[-1]+clamp(last,4.)*horizon+.5*acc*horizon**2])

@dataclass(frozen=True)
class ProfileSelector:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    def select(self,features):
        x=np.asarray(features,float)
        if x.shape!=(7,) or not np.isfinite(x).all(): raise ValueError('invalid features')
        z=(x-self.mean)/self.scale
        predicted_errors=np.r_[1.,z]@self.weights
        return int(np.argmin(predicted_errors))

def train_selector(features,errors):
    x=np.asarray(features,float); y=np.asarray(errors,float)
    if x.ndim!=2 or x.shape[1]!=7 or y.shape!=(len(x),3) or len(x)<10 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('invalid training data')
    mean=x.mean(axis=0); scale=np.maximum(x.std(axis=0),1e-6)
    z=np.column_stack((np.ones(len(x)),(x-mean)/scale))
    penalty=np.eye(z.shape[1])*.05*len(z); penalty[0,0]=0
    w=np.linalg.solve(z.T@z+penalty,z.T@y)
    return ProfileSelector(mean,scale,w)
