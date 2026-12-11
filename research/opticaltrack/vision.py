"""Optional image-level CV adapters. OpenCV imported only on use.

RGB inputs are uint8 HxWx3. Pose conventions: rigid model coordinates in
metres -> camera optical coordinates (x right, y down, z forward).
"""
import numpy as np


def gray(rgb):
    import cv2
    a=np.asarray(rgb)
    if a.ndim!=3 or a.shape[2]!=3 or a.dtype!=np.uint8:
        raise ValueError('expected RGB uint8')
    return cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)


def track_flow(previous,current,points,*,max_roundtrip_px=1.0):
    """Pyramidal LK plus forward-backward consistency; not a detector."""
    import cv2
    a,b=gray(previous),gray(current)
    p=np.asarray(points,dtype=np.float32)
    if (a.shape!=b.shape or p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all()
        or not np.isfinite(max_roundtrip_px) or max_roundtrip_px<=0):
        raise ValueError('invalid flow input')
    if not len(p): return p.copy(),np.empty(0,bool)
    p=p.reshape(-1,1,2)
    q,s,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(21,21),maxLevel=3)
    if q is None: return np.full((len(p),2),np.nan),np.zeros(len(p),bool)
    r,u,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,winSize=(21,21),maxLevel=3)
    if r is None: return np.full((len(p),2),np.nan),np.zeros(len(p),bool)
    q=q.reshape(-1,2)
    valid=(s.ravel()!=0)&(u.ravel()!=0)&(np.linalg.norm(r.reshape(-1,2)-p.reshape(-1,2),axis=1)<=max_roundtrip_px)
    valid&=np.isfinite(q).all(axis=1)&(q[:,0]>=0)&(q[:,0]<a.shape[1])&(q[:,1]>=0)&(q[:,1]<a.shape[0])
    q[~valid]=np.nan
    return q,valid


def rigid_pose(model_points,image_points,K,*,gate_px=2.0):
    """RANSAC PnP for known noncoplanar rigid geometry, refine inliers.
    Returns R,t,inlier indices,RMS; None for insufficient support.
    """
    import cv2
    x=np.asarray(model_points,dtype=np.float64)
    uv=np.asarray(image_points,dtype=np.float64)
    k=np.asarray(K,dtype=np.float64)
    if (x.ndim!=2 or x.shape[1]!=3 or uv.shape!=(len(x),2) or k.shape!=(3,3)
        or not all(np.isfinite(a).all() for a in (x,uv,k))
        or not np.isfinite(gate_px) or gate_px<=0): raise ValueError('invalid pose input')
    if len(x)<6 or np.linalg.matrix_rank(x-x.mean(axis=0))<3: return None
    ok,rv,t,idx=cv2.solvePnPRansac(x,uv,k,None,iterationsCount=100,
            reprojectionError=gate_px,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or idx is None or len(idx)<max(6,int(np.ceil(.65*len(x)))): return None
    idx=idx.ravel()
    if np.linalg.matrix_rank(x[idx]-x[idx].mean(axis=0))<3: return None
    rv,t=cv2.solvePnPRefineLM(x[idx],uv[idx],k,None,rv,t)
    R,_=cv2.Rodrigues(rv)
    if np.any((x[idx]@R.T+t.ravel())[:,2]<=0): return None
    reproj,_=cv2.projectPoints(x[idx],rv,t,k,None)
    error=np.linalg.norm(reproj.reshape(-1,2)-uv[idx],axis=1)
    if np.max(error)>gate_px: return None
    return R,t.ravel(),idx,float(np.sqrt(np.mean(error**2)))


def detect_markers(rgb):
    import cv2
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector=cv2.aruco.ArucoDetector(dictionary,cv2.aruco.DetectorParameters())
    corners,ids,_=detector.detectMarkers(gray(rgb))
    return {} if ids is None else {int(i):c.reshape(4,2) for i,c in zip(ids.ravel(),corners)}
