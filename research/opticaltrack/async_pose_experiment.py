"""Paced offline detector/flow catch-up; same sample, new transformed sequences."""
import json,time
import cv2
import numpy as np
from zoo_pose import ZooPose
from async_inference import LatestInference
from async_pose import AsyncPose
from adaptive_verification_experiment import seq

def run(model,image,scenario):
    frames=list(seq(image,scenario,n=90))
    initial,m=frames[0]
    p=model.infer(initial)[0].pixels
    inv=cv2.invertAffineTransform(m)
    reference=p[:,:2]@inv[:,:2].T+inv[:,2]
    ref_valid=(p[:,2]>=.5)&(p[:,3]>=.5)
    errors=[]; times=[]; ages=[]; late=[]; reasons={}; opportunities=0
    with LatestInference(lambda:model) as worker:
        tr=AsyncPose(worker,max_age_s=.22)
        start=time.monotonic()
        for i,(a,m) in enumerate(frames):
            due=start+i/30
            time.sleep(max(0,due-time.monotonic()))
            late.append(max(0,time.monotonic()-due)*1000)
            tick=time.perf_counter_ns()
            o=tr.update(a,i/30)
            times.append((time.perf_counter_ns()-tick)/1e6)
            v=ref_valid&o.valid; opportunities+=int(ref_valid.sum())
            errors.extend(np.linalg.norm(o.pixels[v]-(reference@m[:,:2].T+m[:,2])[v],axis=1))
            if o.detector_age_s is not None: ages.append(o.detector_age_s*1000)
            reasons[o.reason]=reasons.get(o.reason,0)+1
        stats=worker.stats
    e=np.asarray(errors)
    return dict(frames=len(frames),coverage=len(e)/opportunities,
       p95_px=float(np.percentile(e,95)) if len(e) else None,
       gross_over_20px=int(np.sum(e>20)),max_px=float(e.max()) if len(e) else None,
       update_median_ms=float(np.median(times)),update_p95_ms=float(np.percentile(times,95)),
       deadline_over_33ms=int(np.sum(np.asarray(times)>1000/30)),
       scheduling_lateness_p95_ms=float(np.percentile(late,95)),
       anchor_age_median_ms=float(np.median(ages)) if ages else None,
       anchor_age_p95_ms=float(np.percentile(ages,95)) if ages else None,
       accepted_results=tr.accepted_results,rejected_results=tr.rejected_results,reasons=reasons,worker=stats)
if __name__=='__main__':
    cv2.setNumThreads(2)
    image=cv2.resize(cv2.cvtColor(cv2.imread('.local-models/zoo/pose.jpg'),cv2.COLOR_BGR2RGB),(640,427))
    model=ZooPose('.local-models/zoo')
    r={s:run(model,image,s) for s in ('smooth','stress')}
    open('async-pose-baseline.json','w').write(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r,indent=2))
