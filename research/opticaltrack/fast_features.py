"""Experimental descriptor and cropped-search rigid tracking.

Use the same noncoplanar PnP checks as TextureModel. Crop coordinates are
converted back to the calibrated native image grid before pose estimation.
A crop is a search hint, never an independent measurement.
"""
import numpy as np
from feature_rigid import TextureModel
from vision import gray
from hybrid_rigid import HybridRigid

class FastTextureModel(TextureModel):
    def __init__(self,surfaces,backend='sift',features=900):
        import cv2
        if backend not in ('sift','orb','akaze') or type(features) is not int or not 100<=features<=2000 or not 2<=len(surfaces)<=12:
            raise ValueError('invalid feature configuration')
        self.backend=backend;self.features=features
        self.detector=self._detector()
        self.norm=cv2.NORM_L2 if backend=='sift' else cv2.NORM_HAMMING
        self.ratio=.72 if backend=='sift' else .78
        points=[];desc=[];ids=[]
        for i,(rgb,corners) in enumerate(surfaces):
            c=np.asarray(corners,float);h,w=rgb.shape[:2]
            if c.shape!=(4,3) or not np.isfinite(c).all() or min(h,w)<32 or not np.allclose(c[0]+c[2],c[1]+c[3],atol=1e-6) or np.linalg.norm(np.cross(c[1]-c[0],c[3]-c[0]))<1e-6:
                raise ValueError('invalid texture plane')
            k,d=self._extract(gray(rgb))
            if d is None or len(k)<12:raise ValueError('insufficient reference texture')
            uv=np.array([p.pt for p in k])/[w-1,h-1]
            xyz=c[0]+uv[:,0,None]*(c[1]-c[0])+uv[:,1,None]*(c[3]-c[0])
            points.extend(xyz);desc.extend(d);ids.extend([i]*len(k))
        self.xyz=np.asarray(points);self.descriptors=np.asarray(desc,dtype=np.float32 if backend=='sift' else np.uint8);self.ids=np.asarray(ids)
        if np.linalg.svd(self.xyz-self.xyz.mean(axis=0),compute_uv=False)[-1]<.005:raise ValueError('need noncoplanar texture features')
    def _detector(self):
        import cv2
        if self.backend=='sift':return cv2.SIFT_create(nfeatures=self.features)
        if self.backend=='orb':return cv2.ORB_create(nfeatures=self.features,edgeThreshold=15,fastThreshold=12)
        return cv2.AKAZE_create(threshold=.0005)
    def _extract(self,im):
        k,d=self.detector.detectAndCompute(im,None)
        if d is not None and len(k)>self.features:
            keep=sorted(range(len(k)),key=lambda i:k[i].response,reverse=True)[:self.features]
            k=[k[i] for i in keep];d=d[keep]
        return k,d
    def recognition_copy(self):
        import copy
        other=copy.copy(self);other.detector=self._detector()
        for name in ('xyz','descriptors','ids'):
            a=getattr(self,name).copy();a.setflags(write=False);setattr(other,name,a)
        return other
    def match(self,camera,rgb,*,ratio=None,gate_px=2.5,roi=None):
        import cv2
        ratio=self.ratio if ratio is None else ratio
        if rgb.shape!=(camera.height,camera.width,3) or rgb.dtype!=np.uint8 or not 0<ratio<1 or not np.isfinite(gate_px) or gate_px<=0:raise ValueError('invalid frame or gate')
        x0,y0,x1,y1=(0,0,camera.width,camera.height) if roi is None else roi
        if not all(type(v) is int for v in (x0,y0,x1,y1)) or not 0<=x0<x1<=camera.width or not 0<=y0<y1<=camera.height:raise ValueError('invalid ROI')
        k,d=self._extract(gray(rgb[y0:y1,x0:x1]))
        if d is None or len(k)<12:return None
        bf=cv2.BFMatcher(self.norm)
        forward=bf.knnMatch(self.descriptors,d,k=2)
        backward={m.queryIdx:m.trainIdx for m in bf.match(d,self.descriptors)}
        good=[m for pair in forward if len(pair)==2 for m,n in [pair] if m.distance<ratio*n.distance and backward.get(m.trainIdx)==m.queryIdx]
        if len(good)<12:return None
        return np.array([m.queryIdx for m in good]),np.array([k[m.trainIdx].pt for m in good])+[x0,y0]
    def estimate(self,camera,rgb,*,ratio=None,gate_px=2.5,roi=None):
        m=self.match(camera,rgb,ratio=ratio,gate_px=gate_px,roi=roi)
        r=self.solve(camera,*m,gate_px=gate_px) if m is not None else None
        return r[0] if r is not None else None

def search_region(points,width,height,margin=48):
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=2 or len(p)<12 or not np.isfinite(p).all() or not np.isfinite(margin) or margin<0:return None
    lo=np.maximum(np.floor(p.min(axis=0)-margin),0).astype(int)
    hi=np.minimum(np.ceil(p.max(axis=0)+margin+1),[width,height]).astype(int)
    if np.any(hi-lo<64) or np.prod(hi-lo)>.85*width*height:return None
    return tuple(map(int,[*lo,*hi]))

class CroppedHybrid(HybridRigid):
    """Crop around the last accepted correspondences; periodic full refresh.
    If ROI recognition fails, attempt the full image before declaring loss.
    """
    def __init__(self,model,camera,*,global_every=4,margin=48,**kwargs):
        super().__init__(model,camera,**kwargs)
        if type(global_every) is not int or not 1<=global_every<=20 or not np.isfinite(margin) or margin<0:raise ValueError('invalid ROI limits')
        self.global_every=global_every;self.margin=margin
        self.cropped_calls=0;self.global_calls=0;self.fallbacks=0
    def _detect(self,rgb):
        self.calls+=1
        roi=None if self.pixels is None or (self.calls-1)%self.global_every==0 else search_region(self.pixels,self.camera.width,self.camera.height,self.margin)
        if roi is not None:
            self.cropped_calls+=1
            m=self.model.match(self.camera,rgb,roi=roi)
            r=self.model.solve(self.camera,*m) if m is not None else None
            if r is not None:return r
            self.fallbacks+=1
        self.global_calls+=1
        m=self.model.match(self.camera,rgb)
        return self.model.solve(self.camera,*m) if m is not None else None
