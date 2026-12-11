"""Separate morphology calibration; targeted synthetic elbow/knee/wrist occlusions."""
import json
import numpy as np
from articulated_experiment import body_for,observations
from kinematic_fit import calibrate
from temporal import TemporalTracker
from occlusion import refine_predictions

def run(seeds):
    all_raw=[]; all_refined=[]; paired_raw=[]; paired_refined=[]; by_anchors={}
    for seed in seeds:
        body=body_for(seed)
        priors=calibrate(e for _,e in observations(body,'reach',seed+1000,4,(),36))
        for family in ('reach','step','squat'):
            tr=TemporalTracker()
            for i,(truth,es) in enumerate(observations(body,family,seed+2000,4,(0,),60,True)):
                # Hide different joints for short intervals, independent of error.
                for start,name in [(15,'left_elbow'),(25,'right_wrist'),(40,'left_knee')]:
                    if start<=i<start+4: es[name]=None
                t=i/30; tracks=tr.update(t,es)
                refined=refine_predictions(tracks,es,priors)
                for n,o in tracks.items():
                    if o is None or o.kind!='prediction': continue
                    raw=float(np.linalg.norm(o.position_m-truth[n]))
                    all_raw.append(raw)
                    if n in refined:
                        r=refined[n]; new=float(np.linalg.norm(r.position_m-truth[n]))
                        paired_raw.append(raw); paired_refined.append(new)
                        count=len(r.anchors); by_anchors.setdefault(count,[]).append((raw,new))
                    else: new=raw
                    all_refined.append(new)
    def stats(x):
        a=np.asarray(x)
        return dict(n=len(a),median_cm=float(np.median(a)*100),p95_cm=float(np.percentile(a,95)*100),gross=int(np.sum(a>.10)),max_cm=float(a.max()*100))
    return {'seeds':seeds,'baseline':stats(all_raw),'candidate':stats(all_refined),
        'adjusted_subset_baseline':stats(paired_raw),'adjusted_subset_candidate':stats(paired_refined),
        'anchor_counts':{k:len(v) for k,v in by_anchors.items()},
        'note':'Prediction-only paired metrics; no new observations or coverage; synthetic rigid segments and same simulator family.'}
if __name__=='__main__':
    r=run([1401,1402,1403])
    open('occlusion-baseline.json','w').write(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r,indent=2))
