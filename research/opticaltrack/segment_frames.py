"""Geometric orientation proxies, explicitly not anatomical ISB frames.

Two landmarks constrain an axis, not twist. Three non-collinear landmarks
define a geometric frame, but not necessarily the orientation of a bone.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class AxisEstimate:
    axis: np.ndarray
    angular_sigma_rad: float
    twist_observable: bool=False

@dataclass(frozen=True)
class FrameEstimate:
    rotation: np.ndarray  # columns are local axes expressed in world space
    conditioning: float
    kind: str='geometric_proxy'

def axis_estimate(a,b,sigma_m=.01):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.shape!=(3,) or b.shape!=(3,) or not np.isfinite([*a,*b,sigma_m]).all() or sigma_m<=0:
        raise ValueError('invalid landmark geometry')
    d=b-a; length=np.linalg.norm(d)
    if length<max(.015,4*sigma_m): return None
    return AxisEstimate(d/length,float(np.sqrt(2)*sigma_m/length))

def frame_from_vectors(x_hint,y_hint,*,min_sine=.20):
    a,b=np.asarray(x_hint,float),np.asarray(y_hint,float)
    if a.shape!=(3,) or b.shape!=(3,) or not np.isfinite([*a,*b,min_sine]).all() or not 0<min_sine<=1:
        raise ValueError('invalid frame geometry')
    na,nb=np.linalg.norm(a),np.linalg.norm(b)
    if min(na,nb)<1e-6: return None
    x=a/na; y=b/nb
    z=np.cross(x,y); sine=np.linalg.norm(z)
    if sine<min_sine: return None
    z/=sine; y=np.cross(z,x)
    return FrameEstimate(np.column_stack((x,y,z)),float(sine))

def torso_proxy(joints):
    keys=('left_hip','right_hip','left_shoulder','right_shoulder')
    if any(k not in joints or joints[k] is None for k in keys): return None
    lh,rh,ls,rs=(np.asarray(joints[k],float) for k in keys)
    # Rightward shoulder line plus upward hip-to-shoulder midpoint.
    return frame_from_vectors(rs-ls,(ls+rs-lh-rh)/2)

def bend_plane_proxy(proximal,joint,distal):
    """Normal of limb bend plane; unavailable close to full extension.
    Does not establish forearm pronation/supination or anatomical rotation.
    """
    a,b,c=(np.asarray(p,float) for p in (proximal,joint,distal))
    return frame_from_vectors(b-a,c-b)

def rotation_distance(a,b):
    r=np.asarray(a).T@np.asarray(b)
    return float(np.arccos(np.clip((np.trace(r)-1)/2,-1,1)))
