"""Paired transformed-photo benchmark, using an independent first-frame reference."""
import json,time
import cv2
import numpy as np
from hybrid_pose import HybridPose
from hybrid_pose_experiment import sequence
from verified_pose import VerifiedPose
from zoo_pose import ZooPose

def run(model,image,scenario,factory):
    first,m=next(sequence(image,scenario))
    a=model.infer(first)[0].pixels
    reference=a[:,:2]@cv2.invertAffineTransform(m)[:,:2].T+cv2.invertAffineTransform(m)[:,2]
    ref_valid=(a[:,2]>=.5)&(a[:,3]>=.5)
    tr=factory(model); times=[]; errors=[]; kinds={}; reasons={}; opportunities=0
    for i,(frame,m) in enumerate(sequence(image,scenario)):
        t=time.perf_counter_ns(); result=tr.update(frame,i/30); times.append((time.perf_counter_ns()-t)/1e6)
        truth=reference@m[:,:2].T+m[:,2]; valid=ref_valid&result.valid
        opportunities+=int(ref_valid.sum())
        errors.extend(np.linalg.norm(result.pixels[valid]-truth[valid],axis=1))
        kinds[result.kind]=kinds.get(result.kind,0)+1; reasons[result.reason]=reasons.get(result.reason,0)+1
    x=np.asarray(errors)
    return dict(coverage=len(x)/opportunities,mean_ms=float(np.mean(times)),p95_ms=float(np.percentile(times,95)),
                p95_px=float(np.percentile(x,95)) if len(x) else None,gross=int(np.sum(x>20)),
                max_px=float(x.max()) if len(x) else None,kinds=kinds,reasons=reasons,detector_calls=tr.detector_calls)

if __name__=='__main__':
    cv2.setNumThreads(2)
    image=cv2.cvtColor(cv2.imread('.local-models/zoo/pose.jpg'),cv2.COLOR_BGR2RGB)
    image=cv2.resize(image,(640,427)); model=ZooPose('.local-models/zoo')
    report={s:{k:run(model,image,s,f) for k,f in [('baseline',lambda m:HybridPose(m,max_interval=3)),
        ('verified',lambda m:VerifiedPose(m,max_interval=3))]} for s in ('smooth','stress')}
    open('verified-pose-baseline.json','w').write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
