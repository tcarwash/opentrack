"""Real ONNX inference under a paced synthetic 30 Hz frame producer."""
import json,time
import cv2
import numpy as np
from zoo_pose import ZooPose
from async_inference import LatestInference
from hybrid_pose_experiment import sequence

def run():
    cv2.setNumThreads(2)
    image=cv2.resize(cv2.cvtColor(cv2.imread('.local-models/zoo/pose.jpg'),cv2.COLOR_BGR2RGB),(640,427))
    # Pre-render to avoid measuring the synthetic renderer as producer latency.
    frames=[a for a,_ in sequence(image,'smooth',n=90)]
    submit=[]; ages=[]; stale=0; errors=0; seen=0; late=[]; valid=0
    # Construct the model before the paced loop, but use exclusively in worker.
    model=ZooPose('.local-models/zoo')
    with LatestInference(lambda:model) as worker:
        start=time.monotonic()
        for i,a in enumerate(frames):
            due=start+i/30
            time.sleep(max(0,due-time.monotonic()))
            late.append(max(0,time.monotonic()-due)*1000)
            t=time.perf_counter_ns(); worker.submit(a,i/30)
            submit.append((time.perf_counter_ns()-t)/1e6)
            r=worker.poll(after_sequence=seen,now_capture_s=i/30,max_age_s=10.)
            if r is not None:
                seen=r.sequence; age=i/30-r.capture_s
                ages.append(age*1000)
                if r.error: errors+=1
                elif age>.15: stale+=1
                elif r.value: valid+=1
        stats=worker.stats
    return dict(frames=len(frames),stats_at_end=stats,results_consumed=len(ages),
        fresh_person_results=valid,stale_results=stale,errors=errors,
        submit_median_ms=float(np.median(submit)),submit_p95_ms=float(np.percentile(submit,95)),
        producer_lateness_p95_ms=float(np.percentile(late,95)),
        result_age_median_ms=float(np.median(ages)) if ages else None,
        result_age_p95_ms=float(np.percentile(ages,95)) if ages else None,
        note='Real CPU inference on synthetic paced frames; no flow catch-up or live pipeline, results are not current-frame measurements.')
if __name__=='__main__':
    r=run()
    open('async-baseline.json','w').write(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r,indent=2))
