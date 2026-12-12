"""Paired direct vs hybrid tracking on rendered known textures."""
import json,time
from pathlib import Path
import cv2,numpy as np
from feature_rigid_experiment import fixture,render
from feature_rigid import TextureModel
from hybrid_rigid import HybridRigid
from calibration import CalibratedCamera
from spatial import Camera
from segment_frames import rotation_distance

def run(n=18, intervals=(1,4)):
    cv2.setNumThreads(2)
    s=fixture();m=TextureModel(s)
    c=CalibratedCamera(Camera('cam',[[900,0,400],[0,900,300],[0,0,1]],np.eye(3),[0,0,0]),800,600)
    out={}
    for stress in (False,True):
        frames=[];rng=np.random.default_rng(1021+stress)
        for i in range(n):
            r=cv2.Rodrigues(np.array([.1*np.sin(i*.15),.24*np.cos(i*.2),.13*np.sin(i*.23)]))[0]
            p=np.array([.04*np.sin(i*.2),.025*np.cos(i*.18),.85+.1*np.sin(i*.11)])
            frames.append((render(s,c,r,p,rng,stress,i),p,r))
        for interval in intervals:
            h=HybridRigid(m,c,interval=interval,max_age_s=.15)
            err=[];ang=[];times=[];bad=0;flow=0
            for i,(im,p,r) in enumerate(frames):
                tick=time.perf_counter()
                if interval==1:e=m.estimate(c,im)
                else:
                    o=h.update(im,i/30);e=o.pose if o else None
                    flow+=bool(o and o.kind=='texture_flow')
                times.append((time.perf_counter()-tick)*1000)
                if e:
                    err.append(np.linalg.norm(e.position_m-p)*1000);ang.append(np.degrees(rotation_distance(e.rotation,r)))
                    bad+=bool(stress and i%10==9)
            out[('stress' if stress else 'smooth')+'_'+str(interval)]={'frames':n,'accepted':len(err),'flow_frames':flow,'recognition_calls':n if interval==1 else h.calls,'p95_mm':float(np.percentile(err,95)),'p95_deg':float(np.percentile(ang,95)),'median_ms':float(np.median(times)),'mean_ms':float(np.mean(times)),'p95_ms':float(np.percentile(times,95)),'single_surface_accepts':bad}
    return out
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--frames',type=int,default=18);p.add_argument('--intervals',type=int,nargs='+',default=[1,4]);a=p.parse_args()
    r=run(a.frames,a.intervals);Path('hybrid-rigid-baseline.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
