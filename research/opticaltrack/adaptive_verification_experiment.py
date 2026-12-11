"""Paired fresh transforms of the same public sample image; no anatomical truth."""
import json,time
import numpy as np
import cv2
from verified_pose import VerifiedPose
from zoo_pose import ZooPose

def seq(image,scenario,n=72):
    h,w=image.shape[:2]; rng=np.random.default_rng(3109)
    for i in range(n):
        m=cv2.getRotationMatrix2D((w/2,h/2),6*np.sin(i*.13),1+.04*np.sin(i*.11))
        m[:,2]+=[18*np.sin(i*.17),12*np.sin(i*.08)]
        if scenario=='stress' and 23<=i<49: m[:,2]+=[-28,32]
        a=cv2.warpAffine(image,m,(w,h),borderMode=cv2.BORDER_REFLECT)
        if scenario=='stress':
            a=np.clip(a.astype(float)*(1+.22*np.sin(i*.3))+rng.normal(0,4,a.shape),0,255).astype(np.uint8)
            if 15<=i<21: a[h//3:2*h//3,w//5:w//2]=70
            if 52<=i<58: a=cv2.GaussianBlur(a,(13,13),3)
        yield a,m

def run(model,image,scenario,factory):
    first,m=next(seq(image,scenario)); p=model.infer(first)[0].pixels
    inv=cv2.invertAffineTransform(m); reference=p[:,:2]@inv[:,:2].T+inv[:,2]
    ref_valid=(p[:,2]>=.5)&(p[:,3]>=.5)
    tr=factory(model); errors=[]; times=[]; count=0; reasons={}
    for i,(a,m) in enumerate(seq(image,scenario)):
        t=time.perf_counter_ns(); o=tr.update(a,i/30); times.append((time.perf_counter_ns()-t)/1e6)
        valid=ref_valid&o.valid; count+=int(ref_valid.sum())
        errors.extend(np.linalg.norm(o.pixels[valid]-(reference@m[:,:2].T+m[:,2])[valid],axis=1))
        reasons[o.reason]=reasons.get(o.reason,0)+1
    e=np.asarray(errors)
    return {'coverage':len(e)/count,'p95_px':float(np.percentile(e,95)) if len(e) else None,
        'gross_over_20px':int(np.sum(e>20)), 'mean_ms':float(np.mean(times)), 'p95_ms':float(np.percentile(times,95)),
        'detector_calls':tr.detector_calls,'reasons':reasons}

if __name__=='__main__':
    cv2.setNumThreads(2)
    image=cv2.resize(cv2.cvtColor(cv2.imread('.local-models/zoo/pose.jpg'),cv2.COLOR_BGR2RGB),(640,427))
    m=ZooPose('.local-models/zoo')
    modes={'fixed3':lambda m:VerifiedPose(m,max_interval=3),'fixed5':lambda m:VerifiedPose(m,max_interval=5),
           'adaptive5':lambda m:VerifiedPose(m,max_interval=5,adaptive=True)}
    r={s:{k:run(m,image,s,f) for k,f in modes.items()} for s in ('smooth','stress')}
    open('adaptive-verification-baseline.json','w').write(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r,indent=2))
