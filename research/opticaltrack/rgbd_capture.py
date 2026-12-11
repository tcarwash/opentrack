"""Registered RGB-D frame contract and conservative joint depth sampling.

The driver supplies aligned optical-axis Z and independent validity mask.
No raw Kinect disparity conversion or assumed sensor registration.
"""
from dataclasses import dataclass
import numpy as np
from spatial import JointObservation
from calibration import CalibratedCamera

@dataclass(frozen=True)
class RGBDFrame:
    camera: CalibratedCamera
    rgb: np.ndarray
    depth_m: np.ndarray
    valid: np.ndarray
    rgb_time_s: float
    depth_time_s: float
    calibration_id: str
    depth_sigma_m: float=.025
    def __post_init__(self):
        h,w=self.camera.height,self.camera.width
        rgb=np.asarray(self.rgb);d=np.asarray(self.depth_m,float);v=np.asarray(self.valid,bool)
        if rgb.shape!=(h,w,3) or rgb.dtype!=np.uint8 or d.shape!=(h,w) or v.shape!=(h,w):
            raise ValueError('registered RGB-D dimensions required')
        if any(self.camera.distortion):raise ValueError('RGB and depth must be rectified to the same pinhole grid')
        if not np.isfinite([self.rgb_time_s,self.depth_time_s,self.depth_sigma_m]).all() or self.depth_sigma_m<=0 or not isinstance(self.calibration_id,str) or not self.calibration_id:raise ValueError('invalid metadata')
        if np.any(v&(~np.isfinite(d)|(d<=0))):raise ValueError('invalid marked-valid depth')
        for name,a in [('rgb',rgb),('depth_m',d),('valid',v)]:
            a=a.copy();a.setflags(write=False);object.__setattr__(self,name,a)

def sample_depth(frame,pixel,*,radius=2,max_span_m=.08,min_support=.75,max_skew_s=.012):
    if type(radius) is not int or not 1<=radius<=8 or not np.isfinite([*pixel,max_span_m,min_support,max_skew_s]).all() or not 0<min_support<=1 or min(max_span_m,max_skew_s)<=0:raise ValueError('invalid depth sampler')
    if abs(frame.rgb_time_s-frame.depth_time_s)>max_skew_s:return None
    x,y=np.rint(pixel).astype(int);h,w=frame.depth_m.shape
    if not radius<=x<w-radius or not radius<=y<h-radius or not frame.valid[y,x]:return None
    s=np.s_[y-radius:y+radius+1,x-radius:x+radius+1]
    v=frame.valid[s];z=frame.depth_m[s][v]
    if len(z)<v.size*min_support or np.ptp(z)>max_span_m:return None
    med=float(np.median(z))
    if abs(frame.depth_m[y,x]-med)>max_span_m/2:return None
    return med

def joint_observations(frame,landmarks):
    result={}
    for n,p in landmarks.items():
        d=sample_depth(frame,p.pixel)
        result[n]=JointObservation(frame.camera.camera,p.pixel,frame.rgb_time_s,p.confidence,d,frame.depth_sigma_m)
    return result

def point_cloud(frame,*,stride=4,max_skew_s=.012):
    if type(stride) is not int or not 1<=stride<=64:raise ValueError('invalid stride')
    if abs(frame.rgb_time_s-frame.depth_time_s)>max_skew_s:return np.empty((0,3)),np.empty((0,3),np.uint8)
    y,x=np.indices(frame.depth_m.shape);sel=frame.valid&(y%stride==0)&(x%stride==0)
    uv=np.stack([x[sel],y[sel],np.ones(sel.sum())])
    c=np.linalg.solve(frame.camera.camera.K,uv)*frame.depth_m[sel]
    xyz=(frame.camera.camera.R.T@(c-frame.camera.camera.t[:,None])).T
    return xyz,frame.rgb[sel].copy()

def registered_mm(camera,rgb,depth_mm,valid,rgb_time_s,depth_time_s,calibration_id,*,depth_sigma_m=.025):
    """Explicit conversion of already registered optical-Z millimetres."""
    d=np.asarray(depth_mm,float)*.001
    return RGBDFrame(camera,rgb,d,np.asarray(valid,bool)&np.isfinite(d)&(d>0),rgb_time_s,depth_time_s,calibration_id,depth_sigma_m)
