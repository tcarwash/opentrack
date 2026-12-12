"""Paired stress experiment with background distractors and abrupt motion.
Synthetic textures, not measured headset geometry.
"""
import argparse,json,time
from pathlib import Path
import cv2,numpy as np
from calibration import CalibratedCamera
from spatial import Camera
from feature_rigid_experiment import fixture,render
from fast_features import FastTextureModel,CroppedHybrid
from adaptive_features import AdaptiveHybrid,RegionRecognizer
from segment_frames import rotation_distance

def run(include_async=False,n=24,flow_modes=False):
    cv2.setNumThreads(2)
    s=fixture();m=FastTextureModel(s,'akaze')
    c=CalibratedCamera(Camera('cam',[[900,0,400],[0,900,300],[0,0,1]],np.eye(3),[0,0,0]),800,600)
    out={}
    for scenario in ('stress','clutter'):
        rng=np.random.default_rng(551+len(scenario));frames=[]
        bg=np.full((600,800,3),90,np.uint8)
        for j in range(420):
            x,y=rng.integers([0,0],[800,600]);z=int(rng.integers(30,210))
            cv2.circle(bg,(int(x),int(y)),int(rng.integers(2,9)),(z,z,z),-1)
        for i in range(n):
            r=cv2.Rodrigues(np.array([.1*np.sin(i*.15),.24*np.cos(i*.2),.13*np.sin(i*.23)]))[0]
            p=np.array([.04*np.sin(i*.2),.025*np.cos(i*.18),.85+.1*np.sin(i*.11)])
            if scenario=='clutter':
                p[0]+=.15 if 7<=i<15 else -.08 if i>=15 else 0.
                im=render(s,c,r,p,rng,False,i)
                mask=np.any(im!=90,axis=2);image=bg.copy();image[mask]=im[mask]
                if i%6==3:image[260:335,290:385]=100
                if i%7==4:image=cv2.GaussianBlur(image,(5,5),1.5)
                if i%10==9:
                    # Render only one surface on cluttered background.
                    im=render(s[:1],c,r,p,rng,False,i)
                    mask=np.any(im!=90,axis=2);image=bg.copy();image[mask]=im[mask]
                im=np.clip(image.astype(float)+rng.normal(0,3,image.shape),0,255).astype(np.uint8)
            else:im=render(s,c,r,p,rng,True,i)
            frames.append((im,p,r))
        modes=(['fixed','regional_flow'] if flow_modes else ['fixed','adaptive'])+(['async_full','async_roi'] if include_async else [])
        for mode in modes:
            w=None;recognizer=None
            if mode.startswith('async'):
                from async_rigid import AsyncRigid,Recognizer
                from async_inference import LatestInference
                recognizer=(RegionRecognizer if mode=='async_roi' else Recognizer)(m.recognition_copy(),c)
                # warm a separate detector before timed playback
                recognizer.infer(frames[0][0])
                w=LatestInference(lambda:recognizer)
                h=AsyncRigid(m,c,w,max_age_s=.24,max_points=96)
            else:
                from regional_flow import regional_flow
                kw={'flow':regional_flow} if mode=='regional_flow' else {}
                h=(AdaptiveHybrid if mode=='adaptive' else CroppedHybrid)(m,c,interval=4,max_age_s=.15,max_points=96,**kw)
            err=[];ang=[];times=[];ages=[];late=[];bad=0
            start=time.monotonic()
            try:
                for i,(im,p,r) in enumerate(frames):
                    if w:
                        due=start+i/30;time.sleep(max(0,due-time.monotonic()))
                        late.append(max(0,time.monotonic()-due)*1000)
                    tick=time.perf_counter();o=h.update(im,i/30);times.append((time.perf_counter()-tick)*1000)
                    if o is not None:
                        err.append(np.linalg.norm(o.pose.position_m-p)*1000)
                        ang.append(np.degrees(rotation_distance(o.pose.rotation,r)))
                        ages.append(o.anchor_age_s*1000);bad+=int(i%10==9)
                stats=w.stats if w else {'recognition_calls':h.calls,'crops':h.cropped_calls,'fallbacks':h.fallbacks}
                if w:stats.update(accepted_results=h.accepted,rejected_results=h.rejected)
                if mode=='adaptive':stats['shortened_frames']=h.shortened
            finally:
                if w:w.close()
            def p95(x):return float(np.percentile(x,95)) if x else None
            row={'frames':n,'accepted':len(err),'p95_mm':p95(err),'p95_deg':p95(ang),'mean_ms':float(np.mean(times)),
                 'p95_ms':p95(times),'over_33ms':sum(x>1000/30 for x in times),'p95_anchor_age_ms':p95(ages),
                 'p95_lateness_ms':p95(late),'single_surface_accepts':bad,'stats':stats}
            out[scenario+'_'+mode]=row
            print(scenario,mode,json.dumps(row),flush=True)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--async-modes',action='store_true');p.add_argument('--frames',type=int,default=24);p.add_argument('--flow-modes',action='store_true');a=p.parse_args()
    report=run(a.async_modes,a.frames,a.flow_modes)
    Path('regional-flow-baseline.json' if a.flow_modes else 'adaptive-features-baseline.json').write_text(json.dumps(report,indent=2)+'\n')
