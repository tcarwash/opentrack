"""Fresh-seed paired comparison of optional learned bone priors and horizon policy."""
import json
import numpy as np
from adapter_experiment import observation_session
from temporal import TemporalTracker
from skeleton_prior import BoneGate,AdaptiveHorizon

def run(seeds,stress):
    errors={k:[] for k in ('baseline','bone','adaptive','combined')}
    pred={k:[] for k in errors}; measured={k:[] for k in errors}; total=0
    for seed in seeds:
        for n,d in [(1,(0,)),(3,(0,)),(4,())]:
            gate=BoneGate()
            trackers={k:TemporalTracker(horizon_policy=AdaptiveHorizon() if k in ('adaptive','combined') else None) for k in errors}
            for t,truth,est in observation_session(seed*10+n,n,d,90,stress,stress):
                total+=len(truth); filtered=gate.update(est)
                for k,tr in trackers.items():
                    for j,o in tr.update(t,filtered if k in ('bone','combined') else est).items():
                        if o is None: continue
                        e=float(np.linalg.norm(o.position_m-truth[j]))
                        errors[k].append(e)
                        (pred if o.kind=='prediction' else measured)[k].append(e)
    def stats(v):
        a=np.asarray(v)
        return dict(count=len(a),coverage=len(a)/total,gross=int(np.sum(a>.10)),
                    p95_cm=float(np.percentile(a,95)*100),max_cm=float(a.max()*100))
    return {'total':total,'seeds':seeds,'methods':{k:{'all':stats(errors[k]),'observed':stats(measured[k]),'predicted':stats(pred[k])} for k in errors}}

if __name__=='__main__':
    report={'ordinary':run([81,82,83],False),'stress':run([91,92,93],True)}
    open('prior-baseline.json','w').write(json.dumps(report,indent=2)+'\n')
    for label,section in report.items():
        for k,v in section['methods'].items(): print(label,k,v['all'], 'observed gross',v['observed']['gross'])
