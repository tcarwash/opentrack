"""Constrained joint calibration for shallow phone targets.

Holdouts are never used to fit intrinsics/extrinsics. Validate the stereo
quantity directly: triangulated metric board geometry and two-view pixel
residuals. Keep monocular extrapolation as a diagnostic, not a stereo gate.
"""
import cv2
import numpy as np

def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))

def project(x,k,d,r,t):
    return cv2.projectPoints(np.asarray(x,np.float64),r,t,k,d)[0].reshape(-1,2)

def fit_phone(train,check,size):
    flags=(cv2.CALIB_USE_INTRINSIC_GUESS|cv2.CALIB_FIX_ASPECT_RATIO|
           cv2.CALIB_FIX_PRINCIPAL_POINT|cv2.CALIB_ZERO_TANGENT_DIST|cv2.CALIB_FIX_K3)
    obj=[x[0] for x in train]
    uv=[[x[j+1] for x in train] for j in range(2)]
    ks=[];ds=[]
    for points in uv:
        f=max(size)
        k=np.array([[f,0,size[0]/2],[0,f,size[1]/2],[0,0,1.]],np.float64)
        _,k,d,_,_=cv2.calibrateCamera(obj,points,size,k,np.zeros(5),flags=flags)
        ks.append(k);ds.append(d)
    error,k1,d1,k2,d2,R,T,*_=cv2.stereoCalibrate(obj,*uv,ks[0],ds[0],ks[1],ds[1],size,flags=flags,
                 criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER,100,1e-9))
    T=T.ravel()
    ks=[k1,k2];ds=[d1,d2];reports=[]
    for k,d,points in zip(ks,ds,uv):
        residual=[];normals=[]
        for o,p in zip(obj,points):
            ok,r,t=cv2.solvePnP(o,p,k,d)
            if not ok:raise ValueError('training pose failed')
            residual.extend(np.linalg.norm(project(o,k,d,r,t)-p.reshape(-1,2),axis=1))
            normals.append(cv2.Rodrigues(r)[0][:,2])
        normals=np.array(normals)
        spread=float(np.degrees(np.arccos(np.clip(np.min(normals@normals.T),-1,1))))
        coverage=np.ptp(np.concatenate(points).reshape(-1,2),axis=0)/size
        # Reject extreme focal length or lens maps that fold in the image.
        f=float(k[0,0]);rad=np.hypot(size[0]/2,size[1]/2)/f
        rr=np.linspace(0,rad*1.25,100);k_1,k_2=d.ravel()[:2]
        plausible=bool(.45*max(size)<=f<=2.5*max(size) and np.min(1+3*k_1*rr**2+5*k_2*rr**4)>.1)
        reports.append({'rms_px':rms(residual),'normal_spread_deg':spread,'coverage':coverage.tolist(),'focal_px':f,'lens_plausible':plausible})
    P1=np.c_[np.eye(3),np.zeros(3)]
    P2=np.c_[R,T]
    rr=cv2.Rodrigues(R)[0]
    held=[]
    for o,u,v in check:
        a=cv2.undistortPoints(u,k1,d1).reshape(-1,2)
        b=cv2.undistortPoints(v,k2,d2).reshape(-1,2)
        h=cv2.triangulatePoints(P1,P2,a.T,b.T)
        if not np.isfinite(h).all() or np.any(abs(h[3])<1e-10):raise ValueError('invalid holdout triangulation')
        x=(h[:3]/h[3]).T.astype(np.float64)
        positive=bool(np.all(x[:,2]>0) and np.all((x@R.T+T)[:,2]>0))
        # A rigid transform only: do not fit scale to a held-out board.
        oa=o-o.mean(0);xa=x-x.mean(0)
        U,_,Vt=np.linalg.svd(oa.T@xa)
        rot=Vt.T@U.T
        if np.linalg.det(rot)<0:Vt[-1]*=-1;rot=Vt.T@U.T
        rigid_err=np.linalg.norm(oa@rot.T-xa,axis=1)
        px=[rms(np.linalg.norm(project(x,k1,d1,np.zeros(3),np.zeros(3))-u.reshape(-1,2),axis=1)),
            rms(np.linalg.norm(project(x,k2,d2,rr,T)-v.reshape(-1,2),axis=1))]
        # Explicit pairwise metric lengths on every holdout, no fitted scale.
        a_dist=np.linalg.norm(o[:,None,:]-o[None,:,:],axis=2)
        x_dist=np.linalg.norm(x[:,None,:]-x[None,:,:],axis=2)
        far=a_dist>=.5*np.max(a_dist)
        scale_error=float(np.max(abs(x_dist[far]/a_dist[far]-1)))
        cross=[]
        for aa,buv,ka,da,kb,db,r,t in [(u,v,k1,d1,k2,d2,R,T),(v,u,k2,d2,k1,d1,R.T,-R.T@T)]:
            ok,rv,tv=cv2.solvePnP(o,aa,ka,da)
            if not ok:raise ValueError('holdout pose failed')
            rb=r@cv2.Rodrigues(rv)[0];tb=r@tv.ravel()+t
            cross.append(rms(np.linalg.norm(project(o,kb,db,cv2.Rodrigues(rb)[0],tb)-buv.reshape(-1,2),axis=1)))
        held.append({'max_pixel_rms':max(px),'max_metric_error_mm':1000*float(max(rigid_err)),
                     'max_long_length_relative_error':scale_error,'positive_depth':positive,
                     'monocular_cross_max_rms_px':max(cross)})
    baseline=float(np.linalg.norm(T))
    maxpx=max(h['max_pixel_rms'] for h in held);maxmm=max(h['max_metric_error_mm'] for h in held)
    maxscale=max(h['max_long_length_relative_error'] for h in held)
    failures=[]
    if not .05<=baseline<=2.5:failures.append('baseline')
    if not error<=1.2:failures.append('training stereo RMS')
    if not all(r['rms_px']<=1 and r['normal_spread_deg']>=25 and min(r['coverage'])>=.50 and r['lens_plausible'] for r in reports):failures.append('lens/coverage/tilt')
    if not maxpx<=1.2:failures.append('held-out stereo reprojection')
    if not maxmm<=2.5:failures.append('held-out metric rigidity')
    if not maxscale<=.035:failures.append('held-out length consistency')
    if not all(h['positive_depth'] for h in held):failures.append('held-out positive depth')
    report={'accepted':not failures,'model':'phone-joint-constrained-v1','fit_views':len(train),'holdout_views':len(check),
            'stereo_rms_px':float(error),'holdout_stereo_max_rms_px':maxpx,'holdout_metric_max_error_mm':maxmm,
            'holdout_long_length_max_relative_error':maxscale,
            'holdout_cross_max_rms_px':max(h['monocular_cross_max_rms_px'] for h in held),
            'monocular_cross_is_diagnostic_only':True,'baseline_m':baseline,'cameras':reports,'holdouts':held,'failures':failures,
            'clock':'stationary board; host-arrival pairs, not exposure synchronization',
            'scale':'relative to user-measured board size; not independent physical distance verification'}
    return (k1,d1,k2,d2,R,T),report
