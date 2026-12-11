"""Research-only articulated body generator and observable joint geometry.

A deliberately simplified kinematic model, not an ISB-compliant anatomical
model or a clinical simulator. Segment lengths are configurable independently.
"""
from dataclasses import dataclass
import numpy as np


def minimum_jerk_progress(u):
    """Rest-to-rest scalar path profile, not a universal motion law."""
    x=np.clip(np.asarray(u,dtype=float),0.,1.)
    return x**3*(10+x*(-15+6*x))


def included_angle(a,b,c):
    """Unsigned angle between adjacent segments; axial twist unobservable."""
    x=np.asarray(a)-b; y=np.asarray(c)-b
    n=np.linalg.norm(x)*np.linalg.norm(y)
    if n<1e-12 or not np.isfinite(n): return None
    return float(np.arccos(np.clip(np.dot(x,y)/n,-1,1)))


@dataclass(frozen=True)
class Morphology:
    torso: float=.48
    shoulder_width: float=.38
    hip_width: float=.28
    upper_arm: tuple=(.30,.30)
    forearm: tuple=(.26,.26)
    thigh: tuple=(.43,.43)
    shank: tuple=(.42,.42)
    foot: tuple=(.18,.18)
    neck_head: float=.23

    def __post_init__(self):
        for v in (self.upper_arm,self.forearm,self.thigh,self.shank,self.foot):
            if np.shape(v)!=(2,) or not np.isfinite(v).all() or min(v)<=0:
                raise ValueError('invalid side-specific lengths')
        s=[self.torso,self.shoulder_width,self.hip_width,self.neck_head]
        if not np.isfinite(s).all() or min(s)<=0: raise ValueError('invalid morphology')


def articulated_pose(t,body=Morphology(),family='reach'):
    """17 semantic joints with fixed limb lengths; reach, step or squat.
    Not fitted to human observations; no contacts or dynamics are enforced.
    """
    if not np.isfinite(t) or family not in ('reach','step','squat'):
        raise ValueError('invalid motion')
    phase=2*np.pi*t/2.4
    progress=float(minimum_jerk_progress((1-np.cos(phase))/2))
    root=np.array([.12*np.sin(phase),.96-.18*progress*(family=='squat'),0.])
    yaw=.30*np.sin(phase)
    r=np.array([[np.cos(yaw),0,np.sin(yaw)],[0,1,0],[-np.sin(yaw),0,np.cos(yaw)]])
    p={'pelvis':np.zeros(3),'neck':np.array([0,body.torso,0]),
       'head':np.array([0,body.torso+body.neck_head,0])}
    for i,(side,sgn) in enumerate((('left',-1),('right',1))):
        shoulder=np.array([sgn*body.shoulder_width/2,body.torso-.04,0])
        hip=np.array([sgn*body.hip_width/2,0,0])
        a=.2+1.1*progress if family=='reach' else .25+.2*np.sin(phase+np.pi*i)
        b=a+.2+.9*progress if family=='reach' else a+.35
        elbow=shoulder+body.upper_arm[i]*np.array([sgn*.22,-np.sqrt(1-.22**2)*np.cos(a),-np.sqrt(1-.22**2)*np.sin(a)])
        wrist=elbow+body.forearm[i]*np.array([0,-np.cos(b),-np.sin(b)])
        k=.55*progress if family=='squat' else (.30*np.sin(phase+np.pi*i) if family=='step' else .05)
        bend=.12+.9*progress if family=='squat' else (.15+.45*max(0,np.sin(phase+np.pi*i)) if family=='step' else .12)
        knee=hip+body.thigh[i]*np.array([0,-np.cos(k),-np.sin(k)])
        ankle=knee+body.shank[i]*np.array([0,-np.cos(k-bend),-np.sin(k-bend)])
        toe=ankle+np.array([0,0,-body.foot[i]])
        for n,v in [('shoulder',shoulder),('elbow',elbow),('wrist',wrist),('hip',hip),('knee',knee),('ankle',ankle),('toe',toe)]:
            p[f'{side}_{n}']=v
    return {n:r@v+root for n,v in p.items()}
