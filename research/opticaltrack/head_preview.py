"""Five-landmark head preview, no identity matching or calibrated metric translation.

Generic face shape and estimated focal length make the orientation inferred.
Use image coordinates (+x right, +y down, +z forward) for the model.
"""
from pathlib import Path
import hashlib
import time
from head_selection import HeadSelection
import numpy as np
MODEL_SHA='8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'
NAMES=('right_eye','left_eye','nose','right_mouth','left_mouth')
# Approximate generic face, nose projects toward the camera. Units arbitrary.
FACE=np.array([[-32.,-24.,0.],[32.,-24.,0.],[0.,0.,-23.],[-25.,29.,-3.],[25.,29.,-3.]])

def orientation(points,width,height):
    import cv2
    from scipy.spatial.transform import Rotation
    p=np.asarray(points,float)
    if p.shape!=(5,2) or not np.isfinite(p).all() or width<=0 or height<=0:return None
    if np.any(p<0) or np.any(p[:,0]>=width) or np.any(p[:,1]>=height):return None
    eye=np.linalg.norm(p[1]-p[0])
    if eye<14 or p[1,0]<=p[0,0] or p[4,0]<=p[3,0]:return None
    f=float(max(width,height));K=np.array([[f,0,width/2],[0,f,height/2],[0,0,1.]])
    ok,rv,t=cv2.solvePnP(FACE,p,K,None,flags=cv2.SOLVEPNP_SQPNP)
    if not ok:return None
    r=cv2.Rodrigues(rv)[0]
    if np.min((FACE@r.T+t.ravel())[:,2])<=0:return None
    reproj=cv2.projectPoints(FACE,rv,t,K,None)[0].reshape(5,2)
    rms=float(np.sqrt(np.mean(np.sum((reproj-p)**2,axis=1))))
    angles=Rotation.from_matrix(r).as_euler('xyz',degrees=True)
    if rms>max(2.5,eye*.085) or np.any(np.abs(angles)>[65,75,65]):return None
    return {'pitch_deg':float(angles[0]),'yaw_deg':float(angles[1]),'roll_deg':float(angles[2]),
            'R':r.tolist(),'translation_model':t.ravel().tolist(),'rms_px':rms,'kind':'inferred_generic_face_orientation','metric':False}

class HeadPreview:
    def __init__(self,path='.local-models/yunet/face_detection_yunet_2023mar.onnx'):
        import cv2
        path=Path(path)
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=MODEL_SHA:raise ValueError('YuNet model hash mismatch')
        self.detector=cv2.FaceDetectorYN.create(str(path),'',(320,240),.8,.3,500)
        self.selection=HeadSelection();self.candidate_count=0;self.candidate_boxes=[]
    def infer(self,rgb,t=None,*,target=None):
        import cv2
        h,w=rgb.shape[:2]
        # Half resolution for routine CPU detection, never change pose coordinates.
        sw,sh=max(1,round(w*.5)),max(1,round(h*.5))
        bgr=cv2.cvtColor(cv2.resize(rgb,(sw,sh)),cv2.COLOR_RGB2BGR)
        self.detector.setInputSize((sw,sh))
        _,faces=self.detector.detect(bgr)
        if faces is None and float(bgr.mean())<85.:
            _,faces=self.detector.detect(cv2.convertScaleAbs(bgr,alpha=1.7))
        sx,sy=w/sw,h/sh
        candidates=[]
        for row in ([] if faces is None else faces):
            row=np.asarray(row,float)
            if row.shape!=(15,) or not np.isfinite(row).all():continue
            x,y,a,b=row[:4]*[sx,sy,sx,sy]
            x0,y0=max(0,int(x)),max(0,int(y));x1,y1=min(w,int(x+a)),min(h,int(y+b))
            p=row[4:14].reshape(5,2)*[sx,sy]
            if x1-x0<20 or y1-y0<20 or np.any(p<0) or np.any(p[:,0]>=w) or np.any(p[:,1]>=h):continue
            candidates.append(([x0,y0,x1-x0,y1-y0],p,float(row[-1])))
        self.candidate_count=len(candidates);self.candidate_boxes=[c[0] for c in candidates]
        index=self.selection.choose([c[0] for c in candidates],time.monotonic() if t is None else t,w,h,target=target)
        if index is None:return None
        box,p,score=candidates[index]
        return {'box':box,'points':dict(zip(NAMES,p.tolist())),'score':score,'orientation':orientation(p,w,h)}
