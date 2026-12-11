"""Image-level benchmark: known affine transformations of one photograph.

Landmark reference = initial detector output transformed by known image warp.
This measures temporal consistency, NOT absolute anatomical accuracy.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import cv2
from zoo_pose import ZooPose
from hybrid_pose import HybridPose

def sequence(image,scenario,n=60):
    h,w=image.shape[:2]; rng=np.random.default_rng(242)
    for i in range(n):
        angle=4*np.sin(i*.09); scale=1+.025*np.sin(i*.13)
        m=cv2.getRotationMatrix2D((w/2,h/2),angle,scale)
        m[:,2]+=[15*np.sin(i*.14),9*np.sin(i*.11)]
        if scenario=='stress' and i>=30: m[:,2]+=[36,-24]
        a=cv2.warpAffine(image,m,(w,h),borderMode=cv2.BORDER_REFLECT)
        if scenario=='stress':
            a=np.clip(a.astype(np.float32)*(1+.15*np.sin(i*.27))+rng.normal(0,3,a.shape),0,255).astype(np.uint8)
            if 20<=i<26:
                a[h//4:h//2,w//3:2*w//3]=40
            if 40<=i<44: a=cv2.GaussianBlur(a,(11,11),3)
        yield a,m

def run(model,image,scenario,interval):
    tr=HybridPose(model,max_interval=interval)
    times=[]; flow_times=[]; det_times=[]; errors=[]; counts={}; reasons={}; opportunities=0; valid_n=0
    reference=None; ref_m=None
    for i,(frame,m) in enumerate(sequence(image,scenario)):
        t=time.perf_counter_ns(); result=tr.update(frame,i/30); elapsed=(time.perf_counter_ns()-t)/1e6
        times.append(elapsed); counts[result.kind]=counts.get(result.kind,0)+1; reasons[result.reason]=reasons.get(result.reason,0)+1
        (flow_times if result.kind=='flow' else det_times).append(elapsed)
        if reference is None:
            reference=result.pixels.copy(); ref_valid=result.valid.copy(); ref_m=cv2.invertAffineTransform(m)
            if not ref_valid.any(): raise RuntimeError('no initial landmarks')
            reference=reference@ref_m[:,:2].T+ref_m[:,2]
        truth=reference@m[:,:2].T+m[:,2]
        valid=ref_valid&result.valid
        opportunities+=int(ref_valid.sum()); valid_n+=int(valid.sum())
        errors.extend(np.linalg.norm(result.pixels[valid]-truth[valid],axis=1))
    arr=np.asarray(errors)
    return {'interval':interval,'counts':counts,'reasons':reasons,'detector_calls':tr.detector_calls,
        'mean_ms':float(np.mean(times)),'p95_ms':float(np.percentile(times,95)),
        'flow_median_ms':float(np.median(flow_times)) if flow_times else None,
        'detector_median_ms':float(np.median(det_times)) if det_times else None,
        'coverage':valid_n/opportunities,'median_displacement_error_px':float(np.median(arr)),
        'p95_displacement_error_px':float(np.percentile(arr,95)),'max_displacement_error_px':float(arr.max()),
        'gross_over_20px':int(np.sum(arr>20))}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--image',default='.local-models/zoo/pose.jpg')
    a=p.parse_args(); cv2.setNumThreads(2)
    image=cv2.cvtColor(cv2.imread(a.image),cv2.COLOR_BGR2RGB)
    image=cv2.resize(image,(640,427))
    model=ZooPose('.local-models/zoo')
    report={s:[run(model,image,s,k) for k in (1,3,5)] for s in ('smooth','stress')}
    Path('hybrid-pose-baseline.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
