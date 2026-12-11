"""Experimental independently corroborated 2D detector/flow tracking.

A detector and flow may share failure modes. Agreement is not ground truth.
Cold start requires two detections corroborated through image flow; no output
is emitted for disputed landmarks. Flow is bounded by last confirmed refresh.
"""
import numpy as np
from model_inference import check_rgb
from hybrid_pose import ImageTrack
from vision import track_flow,gray


def checked_flow(a,b,points,*,min_correlation=.60):
    import cv2
    q,valid=track_flow(a,b,points)
    aa,bb=gray(a),gray(b)
    h,w=aa.shape
    for i in np.flatnonzero(valid):
        p=points[i]; r=q[i]
        if any(x[0]<6 or x[0]>w-7 or x[1]<6 or x[1]>h-7 for x in (p,r)):
            valid[i]=False; continue
        x=cv2.getRectSubPix(aa,(11,11),tuple(map(float,p))).astype(float)
        y=cv2.getRectSubPix(bb,(11,11),tuple(map(float,r))).astype(float)
        x-=x.mean(); y-=y.mean()
        norm=np.linalg.norm(x)*np.linalg.norm(y)
        if min(x.std(),y.std())<4 or norm<=1e-9 or np.sum(x*y)/norm<min_correlation:
            valid[i]=False
    q[~valid]=np.nan
    return q,valid


class VerifiedPose:
    def __init__(self,detector,*,max_interval=3,max_age_s=.15,gate_px=14.,min_fraction=.55,flow=checked_flow,adaptive=False):
        if not isinstance(max_interval,int) or max_interval<1 or not np.isfinite([max_age_s,gate_px,min_fraction]).all() or min(max_age_s,gate_px,min_fraction)<=0 or min_fraction>1:
            raise ValueError('invalid settings')
        self.detector=detector; self.flow=flow; self.interval=max_interval
        self.max_age=max_age_s; self.gate=gate_px; self.min_fraction=min_fraction
        self.adaptive=bool(adaptive)
        self.previous=None; self.points=np.full((33,2),np.nan); self.valid=np.zeros(33,bool)
        self.last_time=None; self.last_detection=None; self.frames_since=0; self.detector_calls=0
        self.confirmed=False; self.anchor_count=0

    def _detect(self,rgb):
        self.detector_calls+=1
        out=self.detector.infer(rgb); p=np.full((33,2),np.nan); v=np.zeros(33,bool)
        if out:
            a=np.asarray(out[0].pixels,float)
            if a.shape!=(33,4) or not np.isfinite(a).all(): raise ValueError('invalid detector')
            v=(a[:,2]>=.5)&(a[:,3]>=.5)&(a[:,0]>=0)&(a[:,0]<rgb.shape[1])&(a[:,1]>=0)&(a[:,1]<rgb.shape[0])
            p[v]=a[v,:2]
        return p,v

    def _store(self,rgb,p,v):
        self.previous=rgb.copy(); self.points=p.copy(); self.valid=v.copy()

    def _output(self,t,kind,reason):
        v=self.valid.copy() if kind!='unavailable' else np.zeros(33,bool)
        p=self.points.copy(); p[~v]=np.nan
        age=t-self.last_detection if kind!='unavailable' else None
        return ImageTrack(p,v,kind,t,age,reason)

    def update(self,rgb,t):
        rgb=check_rgb(rgb)
        if not np.isfinite(t) or (self.last_time is not None and t<=self.last_time): raise ValueError('nonmonotonic timestamp')
        gap=self.last_time is not None and t-self.last_time>self.max_age
        self.last_time=t
        if self.previous is None or self.previous.shape!=rgb.shape or gap or not self.valid.any():
            p,v=self._detect(rgb); self._store(rgb,p,v)
            self.confirmed=False; self.last_detection=None; self.frames_since=0; self.anchor_count=int(v.sum())
            return self._output(t,'unavailable','pending_confirmation')
        idx=np.flatnonzero(self.valid)
        q,g=self.flow(self.previous,rgb,self.points[idx]); q=np.asarray(q); g=np.asarray(g,bool)
        if q.shape!=(len(idx),2) or g.shape!=(len(idx),): raise ValueError('invalid flow')
        g &= np.isfinite(q).all(axis=1)&(q[:,0]>=0)&(q[:,0]<rgb.shape[1])&(q[:,1]>=0)&(q[:,1]<rgb.shape[0])
        propagated=np.full((33,2),np.nan); good=np.zeros(33,bool)
        propagated[idx[g]]=q[g]; good[idx[g]]=True
        enough=int(good.sum())>=max(6,self.anchor_count*self.min_fraction)
        fresh=self.confirmed and t-self.last_detection<=self.max_age+1e-9
        interval=self.interval
        if self.adaptive and good.any():
            # These are heuristic image-space risk signals, not anatomical
            # confidence. A large displacement can be legitimate motion.
            fraction=good.sum()/max(1,self.anchor_count)
            delta=q[g]-self.points[idx[g]]
            median_motion=float(np.median(np.linalg.norm(delta,axis=1)))
            dispersion=float(np.median(np.linalg.norm(delta-np.median(delta,axis=0),axis=1)))
            if fraction<.75 or median_motion>12 or dispersion>5:
                interval=1
            elif fraction<.9 or median_motion>5 or dispersion>2:
                interval=min(interval,3)
        refresh=not fresh or self.frames_since+1>=interval or not enough
        if not refresh:
            self._store(rgb,propagated,good); self.frames_since+=1
            return self._output(t,'flow','propagated')
        p,v=self._detect(rgb)
        agree=good&v
        agree &= np.linalg.norm(p-propagated,axis=1)<=self.gate
        # Only accept individually corroborated detector points. No flow-only
        # fallback on disagreement, since a stale or drifting track can agree
        # with itself. Reacquire through a new confirmation pair.
        if agree.sum()>=max(6,self.anchor_count*self.min_fraction):
            p[~agree]=np.nan
            self._store(rgb,p,agree); self.confirmed=True; self.last_detection=t
            self.frames_since=0
            return self._output(t,'detector','corroborated')
        self._store(rgb,p,v); self.confirmed=False; self.last_detection=None
        self.frames_since=0; self.anchor_count=int(v.sum())
        return self._output(t,'unavailable','disagreement')
