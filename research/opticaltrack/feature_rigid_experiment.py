"""Rendered generic textured fixture; no physical headset recognition."""
import json
from pathlib import Path
import cv2,numpy as np
from calibration import CalibratedCamera
from spatial import Camera
from feature_rigid import TextureModel
from segment_frames import rotation_distance

def fixture():
    rng=np.random.default_rng(440);surfaces=[]
    for i,(cx,z) in enumerate([(-.105,.02),(.105,-.035)]):
        im=np.full((180,220),190,np.uint8)
        for _ in range(150):
            x,y=rng.integers([5,5],[215,175]);rad=int(rng.integers(2,9));color=int(rng.integers(15,245))
            cv2.circle(im,(int(x),int(y)),rad,color,-1)
        # Unique naturalistic high-frequency textures, not encoded IDs.
        im=cv2.GaussianBlur(im,(3,3),.5)
        xyz=np.array([[cx-.09,-.074,z],[cx+.09,-.074,z],[cx+.09,.074,z],[cx-.09,.074,z]])
        surfaces.append((cv2.cvtColor(im,cv2.COLOR_GRAY2RGB),xyz))
    return surfaces

def render(surfaces,c,r,p,rng,stress,i):
    im=np.full((c.height,c.width,3),90,np.uint8)
    for j,(rgb,x) in enumerate(surfaces):
        if stress and i%10==9 and j==1:continue
        uv=np.array([c.camera.project(r@v+p)[0] for v in x],np.float32)
        h,w=rgb.shape[:2];src=np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],np.float32)
        H=cv2.getPerspectiveTransform(src,uv)
        a=cv2.warpPerspective(rgb,H,(c.width,c.height));mask=cv2.warpPerspective(np.ones((h,w),np.uint8),H,(c.width,c.height),flags=cv2.INTER_NEAREST)
        im[mask>0]=a[mask>0]
    if stress:
        if i%6==3:im[260:335,290:385]=100
        if i%7==4:im=cv2.GaussianBlur(im,(5,5),1.5)
        im=np.clip(im.astype(float)*(.75+.3*np.sin(i*.2))+rng.normal(0,3,im.shape),0,255).astype(np.uint8)
    return im

def run():
    cv2.setNumThreads(2)
    surfaces=fixture();model=TextureModel(surfaces)
    c=CalibratedCamera(Camera('cam',[[900,0,400],[0,900,300],[0,0,1]],np.eye(3),[0,0,0]),800,600)
    report={}
    for stress in (False,True):
        rng=np.random.default_rng(900+stress);err=[];ang=[];times=[];inliers=[];single_false=0
        import time
        for i in range(24):
            r=cv2.Rodrigues(np.array([.1*np.sin(i*.15),.24*np.cos(i*.2),.13*np.sin(i*.23)]))[0]
            p=np.array([.04*np.sin(i*.2),.025*np.cos(i*.18),.85+.1*np.sin(i*.11)])
            im=render(surfaces,c,r,p,rng,stress,i)
            t=time.perf_counter();e=model.estimate(c,im);times.append((time.perf_counter()-t)*1000)
            if e is not None:
                if stress and i%10==9:single_false+=1
                err.append(np.linalg.norm(e.position_m-p)*1000);ang.append(np.degrees(rotation_distance(e.rotation,r)));inliers.append(e.inliers)
        report['stress' if stress else 'smooth']={'frames':24,'accepted':len(err),'p95_mm':float(np.percentile(err,95)) if err else None,'p95_deg':float(np.percentile(ang,95)) if ang else None,'median_inliers':float(np.median(inliers)) if inliers else None,'median_ms':float(np.median(times)),'single_surface_false_accepts':single_false}
    report['note']='Known synthetic textured planes, ideal intrinsics; not real headset textures, generic object recognition or live capture.'
    return report
if __name__=='__main__':
    r=run();Path('feature-rigid-baseline.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
