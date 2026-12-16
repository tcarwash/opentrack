"""Stereo pose comparison for SIFT, ORB, AKAZE and optional third-party XFeat.

No webcams and no model download. Ground truth is a rendered textured plane
from two synthetic calibrated cameras. Independent stereo observations and
joint reprojection validation are mandatory. This does not benchmark real
occlusions, specular surfaces, physical baseline error, or object discovery.
"""
import argparse,json,time
from pathlib import Path
import cv2,numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from tracking_silhouette_pose_experiment import rig,project
from tracking_research_benchmark import extract_classic,XFeat
from tracking_pose_consistency import verified_stereo_points,stereo_rigid_candidate,check_pose

CENTER=np.array([.08,0.,-.85])
HALF=np.array([.15,.105])

def render(cal,texture,rot=np.eye(3),shift=np.zeros(3),*,occlude=False):
    face=np.array([[-HALF[0],HALF[1],0],[HALF[0],HALF[1],0],
                   [HALF[0],-HALF[1],0],[-HALF[0],-HALF[1],0]])@rot.T+CENTER+shift
    h,w=texture.shape[:2];images=[]
    for cam in cal.cameras:
        uv,z=project(cam,face)
        H=cv2.getPerspectiveTransform(np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]),uv.astype('float32'))
        im=cv2.warpPerspective(texture,H,(cam.width,cam.height),borderValue=(110,110,110))
        if occlude:cv2.rectangle(im,(int(uv[:,0].mean())-15,int(uv[:,1].mean())-45),
                                (int(uv[:,0].mean())+45,int(uv[:,1].mean())+40),(85,85,85),-1)
        images.append(im)
    return images

def textures():
    rng=np.random.default_rng(31);out={}
    gray=cv2.GaussianBlur(rng.integers(0,256,(420,600),np.uint8),(5,5),.8)
    for _ in range(130):
        x,y=map(int,rng.integers([20,20],[580,400]))
        cv2.circle(gray,(x,y),int(rng.integers(4,16)),int(rng.integers(0,255)),-1)
    out['rich']=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    sparse=np.full((420,600,3),162,np.uint8)
    for _ in range(16):
        x,y=map(int,rng.integers([40,40],[560,380]))
        r=int(rng.integers(4,16));c=int(rng.integers(22,95))
        cv2.circle(sparse,(x,y),r,(c,c,c),-1)
    out['sparse']=sparse
    low=np.full((420,600,3),157,np.uint8)
    for _ in range(25):
        x,y=map(int,rng.integers([40,40],[560,380]))
        r=int(rng.integers(4,14));c=int(rng.integers(131,150))
        cv2.circle(low,(x,y),r,(c,c,c),-1)
    out['lowcontrast']=low
    return out

def correspond(d,e,norm,ratio=.78):
    if d is None or e is None or min(len(d),len(e))<2:return {}
    bf=cv2.BFMatcher(norm)
    rev={m.queryIdx:m.trainIdx for m in bf.match(e,d)}
    return {m.queryIdx:m.trainIdx for group in bf.knnMatch(d,e,k=2)
            if len(group)==2 for m,n in [group] if m.distance<ratio*n.distance
            and rev.get(m.trainIdx)==m.queryIdx}

def seed(cal,images,extract,norm):
    f=[extract(im) for im in images]
    correspondences=correspond(f[0][1],f[1][1],norm)
    if len(correspondences)<10:return None
    ids=np.array(list(correspondences.items()),int)
    cam0,cam1=cal.cameras
    u,v=[f[j][0][ids[:,j]] for j in range(2)]
    h=cv2.triangulatePoints(cam0.camera.projection,cam1.camera.projection,u.T,v.T).T
    with np.errstate(invalid='ignore',divide='ignore'):xyz=h[:,:3]/h[:,3:]
    ok=np.isfinite(xyz).all(1)
    for c,p in zip((cam0,cam1),(u,v)):
        xy,z=project(c,xyz)
        ok&=(z>=.12)&(z<=4)&(np.linalg.norm(xy-p,axis=1)<=2)
    xyz=xyz[ok];ids=ids[ok]
    if len(xyz)<10:return None
    choose=[]
    for i,p in enumerate(xyz):
        if all(np.linalg.norm(p-xyz[k])>=.002 for k in choose):choose.append(i)
    xyz=xyz[choose];ids=ids[choose]
    if len(xyz)<10:return None
    sv=np.linalg.svd(xyz-xyz.mean(0),compute_uv=False)/np.sqrt(len(xyz))
    if sv[0]<.012 or sv[1]<.005:return None
    origin=xyz.mean(0)
    return xyz-origin,tuple(f[j][1][ids[:,j]] for j in range(2)),origin

def solve(cal,xyz,descriptors,images,extract,norm):
    obs=[]
    for j,cam in enumerate(cal.cameras):
        p,d=extract(images[j]);mp=correspond(descriptors[j],d,norm)
        ids=np.array(sorted(mp),int)
        uv=p[[mp[i] for i in ids]] if len(ids) else np.empty((0,2))
        obs.append((ids,uv))
    candidates=[]
    if min(len(obs[0][0]),len(obs[1][0]))<6:return None,tuple(len(x[0]) for x in obs)
    local,observed=verified_stereo_points(cal,xyz,obs)
    stereo=stereo_rigid_candidate(local,observed)
    if stereo is not None:candidates.append((stereo[0],stereo[1]))
    for cam,(ids,uv) in zip(cal.cameras,obs):
        if len(ids)<8:continue
        try:
            ok,rvec,tvec,idx=cv2.solvePnPRansac(xyz[ids].astype('float32'),uv.astype('float32'),
                  cam.camera.K,None,iterationsCount=160,reprojectionError=3.5,
                  flags=cv2.SOLVEPNP_EPNP,confidence=.995)
        except cv2.error:continue
        if not ok or idx is None or len(idx)<6:continue
        rc=cv2.Rodrigues(rvec)[0];tc=tvec.ravel()
        r=cam.camera.R.T@rc;t=cam.camera.R.T@(tc-cam.camera.t)
        candidates.append((r,t))
    ranked=[]
    for r,t in candidates:
        weights=[];support=[]
        for c,(idx,uv) in zip(cal.cameras,obs):
            pred,z=project(c,xyz[idx]@r.T+t)
            e=np.linalg.norm(pred-uv,axis=1)
            good=(z>.12)&(z<4)&np.isfinite(e)&(e<4.0)
            weights.append(good)
            support.append(int(good.sum()))
        if min(support)<6 or sum(support)<12:continue
        verify=check_pose(r,t,local,observed)
        if verify is not None and not verify['accepted']:continue
        ranked.append((min(support),sum(support),r,t,weights))
    if not ranked:return None,tuple(len(x[0]) for x in obs)
    _,_,r,t,weights=max(ranked,key=lambda q:(q[0],q[1]))
    def residual(q):
        RR=Rotation.from_rotvec(q[:3]).as_matrix()
        return np.concatenate([(project(c,xyz[ids[mask]]@RR.T+q[3:])[0]-uv[mask]).ravel()
                              for c,(ids,uv),mask in zip(cal.cameras,obs,weights)])
    q=np.r_[Rotation.from_matrix(r).as_rotvec(),t]
    try:fit=least_squares(residual,q,loss='soft_l1',f_scale=1.5,max_nfev=18)
    except ValueError:return None,tuple(len(x[0]) for x in obs)
    r=Rotation.from_rotvec(fit.x[:3]).as_matrix();t=fit.x[3:]
    support=[]
    for c,(ids,uv) in zip(cal.cameras,obs):
        pred,z=project(c,xyz[ids]@r.T+t)
        good=(np.linalg.norm(pred-uv,axis=1)<3.5)&(z>.12)&(z<4)
        support.append(int(good.sum()))
    if min(support)<6:return None,tuple(support)
    verify=check_pose(r,t,local,observed)
    if verify is not None and not verify['accepted']:return None,tuple(support)
    return (r,t),tuple(support)

def run(with_xfeat=False):
    cv2.setNumThreads(2);cal=rig()
    methods=[(k,lambda im,n=k:extract_classic(im,n),
              cv2.NORM_HAMMING if k in ('orb','akaze') else cv2.NORM_L2)
             for k in ('sift','akaze','orb')]
    if with_xfeat:
        p=Path('.local-models/research/xfeat.onnx')
        if not p.is_file():raise ValueError('no XFeat ONNX at '+str(p))
        model=XFeat(p)
        methods.append(('xfeat_onnx_third_party',model.extract,cv2.NORM_L2))
    poses=[('close',0.,np.array([0.,0.,.12])),('far',0.,np.array([0.,0.,-.25])),
           ('yaw25',25.,np.array([0.,0.,-.12])),
           ('yaw45',45.,np.array([0.,0.,-.20]))]
    results={}
    for texturename,texture in textures().items():
        source=render(cal,texture)
        for name,extract,norm in methods:
            t0=time.perf_counter();model=seed(cal,source,extract,norm)
            seed_ms=round((time.perf_counter()-t0)*1000,1)
            rows=[]
            if model is not None:
                xyz,descriptors,origin=model
                for condition,angle,shift in poses:
                    rtrue=Rotation.from_euler('y',angle,degrees=True).as_matrix()
                    images=render(cal,texture,rtrue,shift)
                    t0=time.perf_counter()
                    pose,support=solve(cal,xyz,descriptors,images,extract,norm)
                    ms=round((time.perf_counter()-t0)*1000,1)
                    if pose:
                        r,t=pose
                        true_t=rtrue@(origin-CENTER)+CENTER+shift
                        error_mm=round(float(np.linalg.norm(t-true_t)*1000),2)
                        error_deg=round(float(np.degrees(Rotation.from_matrix(r@rtrue.T).magnitude())),2)
                        correct=(error_mm<15 and error_deg<6)
                    else:error_mm=error_deg=None;correct=False
                    rows.append(dict(condition=condition,matched_by_view=list(support),accepted=correct,
                                     position_error_mm=error_mm,rotation_error_deg=error_deg,total_ms=ms))
            result={'texture':texturename,'backend':name,'seed_points':len(model[0]) if model else 0,
                    'seed_ms':seed_ms,'results':rows}
            results[f'{texturename}_{name}']=result
            print(f'{texturename}/{name}: seed={result["seed_points"]}, accepted={sum(r["accepted"] for r in rows)}/{len(poses)}, timings_ms={[r["total_ms"] for r in rows]}',flush=True)
    return {'experiment':'synthetic_planar_stereo_pose_two_cameras','model_id':'temporary_single_view',
            'input_size':[640,480],'physical_validation':False,'results':results}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--xfeat',action='store_true')
    p.add_argument('--output',type=Path,default=Path('debug/research/stereo-pose-comparison.json'))
    a=p.parse_args()
    d=run(a.xfeat);a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(d,indent=2)+'\n')
