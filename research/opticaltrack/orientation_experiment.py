"""Measure geometric rotation proxies on separately generated articulated bodies."""
import json
import numpy as np
from articulated_experiment import body_for,observations
from segment_frames import axis_estimate,torso_proxy,bend_plane_proxy,rotation_distance

def run():
    errors={'torso':[],'upper_arm_axis':[],'bend_plane':[]}; missing={k:0 for k in errors}; total={k:0 for k in errors}
    for seed in (1501,1502,1503):
        for family in ('reach','step','squat'):
            for truth,es in observations(body_for(seed),family,seed+2000,3,(0,),45,True):
                p={n:e.position_m for n,e in es.items() if e is not None}
                total['torso']+=1
                a,b=torso_proxy(truth),torso_proxy(p)
                if a is None or b is None: missing['torso']+=1
                else: errors['torso'].append(rotation_distance(a.rotation,b.rotation))
                for side in ('left','right'):
                    names=[side+'_'+n for n in ('shoulder','elbow','wrist')]
                    for key in ('upper_arm_axis','bend_plane'):
                        total[key]+=1
                        needed=names[:2] if key=='upper_arm_axis' else names
                        if any(n not in p for n in needed): missing[key]+=1; continue
                        fn=axis_estimate if key=='upper_arm_axis' else bend_plane_proxy
                        a,b=fn(*(truth[n] for n in needed)),fn(*(p[n] for n in needed))
                        if a is None or b is None: missing[key]+=1; continue
                        err=np.arccos(np.clip(np.dot(a.axis,b.axis),-1,1)) if key=='upper_arm_axis' else rotation_distance(a.rotation,b.rotation)
                        errors[key].append(err)
    return {k:dict(n=len(v),coverage=len(v)/total[k],median_deg=float(np.degrees(np.median(v))),p95_deg=float(np.degrees(np.percentile(v,95))),missing=missing[k]) for k,v in errors.items()}
if __name__=='__main__':
    r=run()
    open('orientation-baseline.json','w').write(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r,indent=2))
