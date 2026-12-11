"""Idealized shared flash reference sampled by independent camera clocks."""
import json
from pathlib import Path
import numpy as np
from optical_sync import transition_brackets,match_schedule

def run(fps,seed):
    rng=np.random.default_rng(seed)
    events=np.cumsum(rng.uniform(.27,.61,48))
    reference=[(t-.0005,t+.0005,(i+1)%2) for i,t in enumerate(events)]
    results=[]
    for scale,offset,phase in [(1.00023,.031,.002),(.99981,-.024,.009)]:
        local=np.arange(-.2,events[-1]+.3,1/fps)+phase
        ref=local*scale+offset
        # Box integration over 4 ms exposure; noise added to observed luminance.
        sub=ref[:,None]+np.linspace(-.002,.002,21)
        levels=(np.searchsorted(events,sub,side='right')%2).mean(axis=1)
        levels=np.clip(levels+rng.normal(0,.025,len(levels)),0,1)
        brackets=transition_brackets(local,levels,exposure_half_s=.002)
        c=match_schedule(brackets,reference)
        x=np.linspace(max(c.span[0],.5),min(c.span[1],events[-1]-.5),40)
        out=[c.convert(t) for t in x]
        errors=np.abs(np.array([v[0] for v in out])-(x*scale+offset))
        half=np.array([v[1] for v in out])
        results.append({'edges':len(brackets),'max_midpoint_error_ms':float(errors.max()*1000),
            'max_bound_halfwidth_ms':float(half.max()*1000),'all_truth_in_bounds':bool(np.all(errors<=half+1e-8))})
    return {'fps':fps,'cameras':results,'worst_pair_uncertainty_ms':sum(c['max_bound_halfwidth_ms'] for c in results),
        'note':'Ideal exposure clocks, known complete event identity, measured reference intervals assumed; no monitor or hardware validation.'}
if __name__=='__main__':
    r=[run(f,610+f) for f in (30,60,120)]
    Path('optical-sync-baseline.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
