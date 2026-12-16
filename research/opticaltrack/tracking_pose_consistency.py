"""Independent cross-camera 3D pose evidence for research-track rigidity.

No learned models. A joint 2D reprojection fit on a nearly planar map can
support ambiguous orientation hypotheses. Paired views can triangulate the
same learned landmark; 3D-to-3D rigid agreement tests those hypotheses.
Only independently matched, physically valid stereo landmarks contribute.
"""
import cv2
import numpy as np


def kabsch(local,observed):
    a=np.asarray(local,float);b=np.asarray(observed,float)
    if len(a)<3 or b.shape!=a.shape:raise ValueError('needs 3+ corresponding 3D points')
    ma=a.mean(0);mb=b.mean(0)
    u,s,vh=np.linalg.svd((a-ma).T@(b-mb),full_matrices=True)
    r=vh.T@np.diag([1,1,np.linalg.det(vh.T@u.T)])@u.T
    return r,mb-r@ma


def verified_stereo_points(cal,xyz,observations,max_reprojection_px=2.5):
    """Return the local and observed XYZ for shared, physically valid stereo IDs."""
    (ids0,uv0),(ids1,uv1)=observations
    lookup={int(i):p for i,p in zip(ids1,uv1)}
    which=[k for k,i in enumerate(ids0) if int(i) in lookup]
    if len(which)<3:return np.empty((0,3)),np.empty((0,3))
    u=np.array([uv0[k] for k in which],float)
    v=np.array([lookup[int(ids0[k])] for k in which],float)
    local=xyz[np.asarray(ids0,int)[which]]
    a,b=cal.cameras
    H=cv2.triangulatePoints(a.camera.projection,b.camera.projection,u.T,v.T).T
    with np.errstate(divide='ignore',invalid='ignore'):
        observed=H[:,:3]/H[:,3,None]
    valid=(np.abs(H[:,3])>1e-12)&np.isfinite(observed).all(1)
    for cam,p in zip((a,b),(u,v)):
        camera_points=observed@cam.camera.R.T+cam.camera.t
        z=camera_points[:,2]
        projected=camera_points@cam.camera.K.T
        with np.errstate(divide='ignore',invalid='ignore'):
            xy=projected[:,:2]/projected[:,2,None]
        valid&=(z>.12)&(z<4)&(np.linalg.norm(xy-p,axis=1)<max_reprojection_px)
    return local[valid],observed[valid]


def stereo_rigid_candidate(local,observed,max_error=.014):
    """RANSAC Kabsch with conservative support and spatial-spread gates."""
    if len(local)<8:return None
    rng=np.random.default_rng(541)
    best=np.zeros(len(local),bool)
    for _ in range(140):
        sel=rng.choice(len(local),3,replace=False)
        x=local[sel]
        if np.linalg.norm(np.cross(x[1]-x[0],x[2]-x[0]))<1e-5:continue
        r,t=kabsch(x,observed[sel])
        keep=np.linalg.norm(local@r.T+t-observed,axis=1)<max_error
        if keep.sum()>best.sum():best=keep
        if best.mean()>.9:break
    if best.sum()<8 or best.mean()<.60:return None
    r,t=kabsch(local[best],observed[best])
    final=np.linalg.norm(local@r.T+t-observed,axis=1)
    keep=final<max_error
    if keep.sum()<8 or keep.mean()<.60:return None
    r,t=kabsch(local[keep],observed[keep])
    return r,t,keep


def check_pose(r,t,local,observed,*,max_error=.018):
    if len(local)<8:return None
    dist=np.linalg.norm(local@r.T+t-observed,axis=1)
    return {'tested':int(len(dist)),'inliers':int((dist<max_error).sum()),
            'median_error_m':float(np.median(dist)),
            'accepted':bool((dist<max_error).mean()>=.65 and np.median(dist)<.010)}
