"""Experimental causal SO(3) head motion layers, never metric or VR output."""
import math
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation

def rotation(r):
    a=np.asarray(r,float)
    if a.shape!=(3,3) or not np.isfinite(a).all() or not np.allclose(a.T@a,np.eye(3),atol=1e-5) or abs(np.linalg.det(a)-1)>1e-5:
        raise ValueError('invalid rotation')
    return Rotation.from_matrix(a)

def describe(r):
    x,y,z=r.as_euler('xyz',degrees=True)
    return {'R':r.as_matrix().tolist(),'pitch_deg':float(x),'yaw_deg':float(y),'roll_deg':float(z)}

class HeadMotion:
    def __init__(self,*,min_cutoff=2.,max_cutoff=15.,beta=.08,predict_s=.025,max_speed_deg=360.,max_gap_s=.12):
        if not np.isfinite([min_cutoff,max_cutoff,beta,predict_s,max_speed_deg,max_gap_s]).all() or not 0<min_cutoff<=max_cutoff or beta<0 or not 0<=predict_s<=.05 or not 0<max_speed_deg<=720 or not 0<max_gap_s<=.3:
            raise ValueError('invalid filter settings')
        self.low=min_cutoff;self.high=max_cutoff;self.beta=beta;self.horizon=predict_s;self.speed=math.radians(max_speed_deg);self.gap=max_gap_s
        self.last=None;self.raw=None;self.filtered=None;self.velocity=np.zeros(3);self.epoch=0;self.history=deque()
    def reset(self):
        self.raw=None;self.filtered=None;self.velocity=np.zeros(3);self.epoch+=1;self.history.clear()
    def update(self,t,matrix,*,new_target=False):
        if not np.isfinite(t) or (self.last is not None and t<=self.last):raise ValueError('invalid timestamp')
        dt=None if self.last is None else t-self.last
        self.last=t
        if new_target or (dt is not None and dt>self.gap):self.reset()
        if matrix is None:
            # No stale or extrapolated output through a missing observation.
            if self.raw is not None:self.reset()
            return None
        r=rotation(matrix)
        if self.raw is None:
            self.raw=r;self.filtered=r;self.velocity=np.zeros(3)
        else:
            delta=(r*self.raw.inv()).as_rotvec()
            v=delta/dt
            n=np.linalg.norm(v)
            if n>self.speed:
                # Discontinuity: withhold and reset instead of interpreting as fast motion.
                self.reset();return None
            av=1-math.exp(-2*math.pi*4*dt)
            self.velocity+=av*(v-self.velocity)
            cutoff=min(self.high,self.low+self.beta*math.degrees(float(np.linalg.norm(self.velocity))))
            a=1-math.exp(-2*math.pi*cutoff*dt)
            self.filtered=Rotation.from_rotvec(a*(r*self.filtered.inv()).as_rotvec())*self.filtered
            self.raw=r
        # Predict only from a valid current fit, no blind gap extrapolation.
        step=self.velocity*self.horizon
        n=np.linalg.norm(step);cap=math.radians(8.)
        if n>cap:step*=cap/n
        predicted=Rotation.from_rotvec(step)*self.filtered
        # Sustained net rotation across a short window is less susceptible
        # to frame-to-frame measurement noise than instantaneous speed.
        self.history.append((t,r))
        while len(self.history)>1 and t-self.history[0][0]>.14:self.history.popleft()
        span=t-self.history[0][0]
        gain=0.
        if span>=.06:
            net=(r*self.history[0][1].inv()).as_rotvec()
            speed=math.degrees(float(np.linalg.norm(net)))/span
            path=sum((b[1]*a[1].inv()).magnitude() for a,b in zip(self.history,list(self.history)[1:]))
            coherence=float(np.linalg.norm(net))/max(path,1e-9)
            gain=min(1.,max(0.,(speed-15.)/40.))*min(1.,max(0.,(coherence-.35)/.4))
            # Do not lead in the opposite direction from recent motion.
            if np.dot(net,self.velocity)<=0:gain=0.
        adaptive=Rotation.from_rotvec(step*gain)*self.filtered
        return {'raw':describe(r),'filtered':describe(self.filtered),'predicted':describe(predicted),'adaptive':describe(adaptive),'prediction_gain':gain,
                'prediction_ms':self.horizon*1000,'epoch':self.epoch,'speed_deg_s':math.degrees(float(np.linalg.norm(self.velocity))),
                'kind':'inferred_orientation_preview'}

class LiveRates:
    def __init__(self,window_s=2.):
        self.window=window_s;self.rows=deque()
    def update(self,t,processing_ms,available):
        self.rows.append((t,processing_ms,bool(available)))
        while len(self.rows)>1 and t-self.rows[0][0]>self.window:self.rows.popleft()
        a=list(self.rows)
        fps=(len(a)-1)/(a[-1][0]-a[0][0]) if len(a)>1 and a[-1][0]>a[0][0] else None
        return {'processed_fps':fps,'processing_p95_ms':float(np.percentile([x[1] for x in a],95)),
                'availability':sum(x[2] for x in a)/len(a),'samples':len(a)}
