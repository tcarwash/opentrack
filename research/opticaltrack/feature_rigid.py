"""Known textured surface model to rigid pose, without fiducial IDs.

Reference textures must correspond to measured object-local 3D planes.
This is not generic object recognition or a measured Rift S model.
"""
from dataclasses import dataclass
import numpy as np
from vision import gray,rigid_pose

@dataclass(frozen=True)
class FeaturePose:
    position_m: np.ndarray
    rotation: np.ndarray
    inliers: int
    surfaces: int
    rms_px: float
    kind: str='rigid_texture_pose'

class TextureModel:
    def __init__(self,surfaces):
        import cv2
        if not 2<=len(surfaces)<=12:raise ValueError('need 2–12 surfaces')
        self.sift=cv2.SIFT_create(nfeatures=1200)
        points=[];desc=[];ids=[]
        for i,(rgb,corners) in enumerate(surfaces):
            c=np.asarray(corners,float);h,w=rgb.shape[:2]
            if c.shape!=(4,3) or not np.isfinite(c).all() or min(h,w)<32 or not np.allclose(c[0]+c[2],c[1]+c[3],atol=1e-6) or np.linalg.norm(np.cross(c[1]-c[0],c[3]-c[0]))<1e-6:raise ValueError('invalid texture plane')
            k,d=self.sift.detectAndCompute(gray(rgb),None)
            if d is None or len(k)<12:raise ValueError('insufficient reference texture')
            uv=np.array([p.pt for p in k])/[w-1,h-1]
            xyz=c[0]+uv[:,0,None]*(c[1]-c[0])+uv[:,1,None]*(c[3]-c[0])
            points.extend(xyz);desc.extend(d);ids.extend([i]*len(k))
        self.xyz=np.asarray(points);self.descriptors=np.asarray(desc,np.float32);self.ids=np.asarray(ids)
        if np.linalg.svd(self.xyz-self.xyz.mean(axis=0),compute_uv=False)[-1]<.005:raise ValueError('need noncoplanar texture features')
    def match(self,camera,rgb,*,ratio=.72,gate_px=2.5):
        import cv2
        if rgb.shape[:2]!=(camera.height,camera.width) or not 0<ratio<1 or not np.isfinite(gate_px) or gate_px<=0:raise ValueError('invalid camera or match gates')
        k,d=self.sift.detectAndCompute(gray(rgb),None)
        if d is None or len(d)<12:return None
        bf=cv2.BFMatcher(cv2.NORM_L2)
        forward=bf.knnMatch(self.descriptors,d,k=2)
        backward={m.queryIdx:m.trainIdx for m in bf.match(d,self.descriptors)}
        good=[m for pair in forward if len(pair)==2 for m,n in [pair] if m.distance<ratio*n.distance and backward.get(m.trainIdx)==m.queryIdx]
        if len(good)<12:return None
        idx=np.array([m.queryIdx for m in good]); pixels=np.array([k[m.trainIdx].pt for m in good])
        return idx,pixels

    def solve(self,camera,idx,pixels,*,gate_px=2.5):
        x=self.xyz[idx];ids=self.ids[idx]
        uv=camera.undistort(pixels)
        fit=rigid_pose(x,uv,camera.camera.K,gate_px=gate_px)
        if fit is None:return None
        r,t,keep,rms=fit
        if len(keep)<12 or np.linalg.svd(x[keep]-x[keep].mean(axis=0),compute_uv=False)[-1]<.003:return None
        _,counts=np.unique(ids[keep],return_counts=True)
        if np.sum(counts>=4)<2:return None
        c=camera.camera
        return FeaturePose(c.R.T@(t-c.t),c.R.T@r,len(keep),int(np.sum(counts>=4)),rms),idx[keep],pixels[keep]

    def estimate(self,camera,rgb,*,ratio=.72,gate_px=2.5):
        matched=self.match(camera,rgb,ratio=ratio,gate_px=gate_px)
        if matched is None:return None
        result=self.solve(camera,*matched,gate_px=gate_px)
        return result[0] if result is not None else None
