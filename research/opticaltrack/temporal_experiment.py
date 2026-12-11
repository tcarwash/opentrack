"""Compare causal temporal tracking with raw and learned gates; no refitting."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from adapters import FeatureHistory,ReliabilityModel,hand_gate
from adapter_experiment import observation_session
from temporal import TemporalTracker
from simulate import JOINTS


def run(seeds,frames,stress=False,burst=False,compare_hybrid=False):
    model=ReliabilityModel.load(Path(__file__).with_name('synthetic-reliability-model.json'))
    data={k:[] for k in ['raw','fixed_gate','learned_gate','temporal_observed','temporal_all']}
    if compare_hybrid: data.update(hybrid_observed=[],hybrid_all=[])
    predicted=[]; times=[]; total=0; longest_gaps=[]; observation_errors=[]
    for seed in seeds:
        for n,d in [(1,(0,)),(3,(0,))]:
            history=FeatureHistory(); tracker=TemporalTracker(); hybrid=TemporalTracker() if compare_hybrid else None
            gaps={j:0 for j in JOINTS}
            for t,truth,est in observation_session(seed*10+n,n,d,frames,stress,burst):
                total+=len(truth)
                features=history.update(t,est)
                for name,f in features.items():
                    err=float(np.linalg.norm(est[name].position_m-truth[name]))
                    data['raw'].append(err)
                    if hand_gate(f): data['fixed_gate'].append(err)
                    if model.accepts(f): data['learned_gate'].append(err)
                start=time.perf_counter_ns()
                tracked=tracker.update(t,est)
                times.append((time.perf_counter_ns()-start)/1e6)
                if hybrid is not None:
                    gated={name:e if name in features and model.accepts(features[name]) else None
                           for name,e in est.items()}
                    for name,o in hybrid.update(t,gated).items():
                        if o is None: continue
                        e=float(np.linalg.norm(o.position_m-truth[name]))
                        data['hybrid_all'].append(e)
                        if o.kind=='observation': data['hybrid_observed'].append(e)
                for name,o in tracked.items():
                    if o is None:
                        gaps[name]+=1; continue
                    longest_gaps.append(gaps[name]); gaps[name]=0
                    e=float(np.linalg.norm(o.position_m-truth[name]))
                    data['temporal_all'].append(e)
                    if o.kind=='observation':
                        data['temporal_observed'].append(e)
                    else: predicted.append(e)
            longest_gaps.extend(gaps.values())
    def describe(values):
        x=np.asarray(values)
        return {'count':len(x),'coverage':len(x)/total,'gross_errors':int(np.sum(x>.10)),
                'median_cm':float(np.median(x)*100),'p95_cm':float(np.percentile(x,95)*100),
                'max_cm':float(np.max(x)*100)}
    return {'seeds':seeds,'total':total,'methods':{k:describe(v) for k,v in data.items()},
            'predicted_only':describe(predicted),'temporal_max_gap_frames':max(longest_gaps),
            'tracker_update_ms':{'median':float(np.median(times)),'p95':float(np.percentile(times,95))}}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--frames',type=int,default=90)
    p.add_argument('--report',default=None); p.add_argument('--hybrid',action='store_true'); a=p.parse_args()
    if a.frames<40: p.error('at least 40 frames required')
    report={'frames':a.frames,'note':'New seeds; synthetic only; wall times are host-specific and exclude reconstruction.',
            'ordinary':run([61,62,63] if a.hybrid else [41,42,43],a.frames,compare_hybrid=a.hybrid),
            'stress_occlusion':run([71,72,73] if a.hybrid else [51,52,53],a.frames,True,True,compare_hybrid=a.hybrid)}
    Path(a.report or ('temporal-hybrid.json' if a.hybrid else 'temporal-baseline.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
