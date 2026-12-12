"""Paired descriptor and ROI benchmark on the existing rendered fixture."""
import json,time
from pathlib import Path
import cv2,numpy as np
from calibration import CalibratedCamera
from spatial import Camera
from fast_features import FastTextureModel,CroppedHybrid
from hybrid_rigid import HybridRigid
from feature_rigid_experiment import fixture,render
from segment_frames import rotation_distance

def run(n=18):
    cv2.setNumThreads(2)
    surfaces=fixture();c=CalibratedCamera(Camera('cam',[[900,0,400],[0,900,300],[0,0,1]],np.eye(3),[0,0,0]),800,600)
    models={name:FastTextureModel(surfaces,name) for name in ('sift','orb','akaze')}
    report={}
    for stress in (False,True):
        rng=np.random.default_rng(1021+stress);frames=[]
        for i in range(n):
            r=cv2.Rodrigues(np.array([.1*np.sin(i*.15),.24*np.cos(i*.2),.13*np.sin(i*.23)]))[0]
            p=np.array([.04*np.sin(i*.2),.025*np.cos(i*.18),.85+.1*np.sin(i*.11)])
            frames.append((render(surfaces,c,r,p,rng,stress,i),p,r))
        for name,mode in [('sift','direct'),('orb','direct'),('akaze','direct'),('sift','hybrid'),('sift','crop'),('orb','crop'),('akaze','crop')]:
            m=models[name];h=None
            if mode=='hybrid':h=HybridRigid(m,c,interval=4,max_age_s=.15,max_points=96)
            if mode=='crop':h=CroppedHybrid(m,c,interval=4,max_age_s=.15,max_points=96)
            err=[];ang=[];times=[];bad=0
            for i,(im,p,r) in enumerate(frames):
                tick=time.perf_counter()
                if h:
                    o=h.update(im,i/30);e=o.pose if o else None
                else:e=m.estimate(c,im)
                times.append((time.perf_counter()-tick)*1000)
                if e is not None:
                    err.append(np.linalg.norm(e.position_m-p)*1000);ang.append(np.degrees(rotation_distance(e.rotation,r)));bad+=int(stress and i%10==9)
            result={'frames':n,'accepted':len(err),'p95_mm':float(np.percentile(err,95)) if err else None,'p95_deg':float(np.percentile(ang,95)) if ang else None,'median_ms':float(np.median(times)),'mean_ms':float(np.mean(times)),'p95_ms':float(np.percentile(times,95)),'over_33ms':sum(t>1000/30 for t in times),'single_surface_accepts':bad}
            if h:result['recognition_calls']=h.calls
            if mode=='crop':result.update(crop_calls=h.cropped_calls,global_calls=h.global_calls,fallbacks=h.fallbacks)
            key=('stress' if stress else 'smooth')+'_'+name+'_'+mode
            report[key]=result
            print(key,json.dumps(result),flush=True)
    return report
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--frames',type=int,default=18);a=p.parse_args()
    Path('fast-features-baseline.json').write_text(json.dumps(run(a.frames),indent=2)+'\n')
