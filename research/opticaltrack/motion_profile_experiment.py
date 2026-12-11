"""Train on synthetic articulated motion, evaluate disjoint bodies/families.

Uses noisy, missing metric joint samples, not reconstructed camera outputs.
No future truth enters inference features. Fixed 2-frame forecast.
"""
import json
from collections import deque
import numpy as np
from biomechanics import articulated_pose
from articulated_experiment import body_for
from motion_profiles import candidates,train_selector,PROFILES

def dataset(seeds,families,stress=False):
    xs=[]; ys=[]; total=0
    for seed in seeds:
        body=body_for(seed); rng=np.random.default_rng(seed+5000)
        for family in families:
            speed=rng.uniform(.65,1.7 if stress else 1.25); phase=rng.uniform(0,3)
            poses=[articulated_pose(i/30*speed+phase,body,family) for i in range(102)]
            hist={n:deque(maxlen=5) for n in poses[0]}
            for i,pose in enumerate(poses[:-2]):
                t=i/30
                for n,p in pose.items():
                    total+=1
                    h=hist[n]
                    if rng.random()<.08: continue
                    if h and t-h[-1][0]>.15: h.clear()
                    h.append((t,p+rng.normal(0,.012 if stress else .006,3)))
                    result=candidates(h)
                    if result is None: continue
                    f,preds=result; xs.append(f)
                    ys.append(np.linalg.norm(preds-poses[i+2][n],axis=1))
    return np.asarray(xs),np.asarray(ys),total

def report(model,x,y,total):
    idx=np.array([model.select(f) for f in x]); chosen=y[np.arange(len(y)),idx]
    def stats(a): return {'median_cm':float(np.median(a)*100),'p95_cm':float(np.percentile(a,95)*100),'gross':int(np.sum(a>.10))}
    return {'opportunities':total,'evaluated':len(y),'profiles':{k:stats(y[:,i]) for i,k in enumerate(PROFILES)},
      'learned':stats(chosen),'oracle':stats(y.min(axis=1)),
      'selection_counts':{k:int(np.sum(idx==i)) for i,k in enumerate(PROFILES)}}

if __name__=='__main__':
    x,y,_=dataset([1101,1102,1103,1104],['reach','step'])
    model=train_selector(x,y)
    results={'training_rows':len(x),'horizon_ms':200/3,'tests':{}}
    for label,seeds,families,stress in [
        ('unseen_bodies',[1201,1202,1203],['reach','step'],False),
        ('unseen_family',[1301,1302,1303],['squat'],True)]:
        a,b,n=dataset(seeds,families,stress)
        results['tests'][label]=report(model,a,b,n)
    open('motion-profile-baseline.json','w').write(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))
