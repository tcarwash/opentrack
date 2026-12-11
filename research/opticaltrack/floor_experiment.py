"""Controlled landmark-level contact test, no full-body dynamics.

Known planted/swing/slide labels, noisy observations, missed frames and
a held-out slow floor slide specifically test the contact ambiguity.
"""
import json
import numpy as np
from floor_contact import Floor,ContactTracker

def trajectory(i,slow=False):
    phase=i%120; cycle=i//120
    base=cycle*.35
    if phase<40: return np.array([base,.025,0.]),True
    if phase<70:
        u=(phase-40)/30
        return np.array([base+.35*u,.025+.13*np.sin(np.pi*u),0.]),False
    if phase<90: return np.array([base+.35,.025,0.]),True
    # Move along the floor, deliberately not contact-stationary.
    u=(phase-90)/30
    return np.array([base+.35+( .06 if slow else .16)*u,.025,0.]),False

def run(seeds,slow=False):
    raw=[]; adjusted=[]; planted_raw=[]; planted_adjusted=[]; moving_raw=[]; moving_adjusted=[]
    tp=fp=fn=tn=0; slips_raw=[]; slips_adjusted=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        tr=ContactTracker(Floor([0,1,0],0)); last=None
        for i in range(360):
            truth,planted=trajectory(i,slow)
            obs=truth+rng.normal(0,.012,3)
            if rng.random()<.02:
                tr.update(i/30,None); last=None; continue
            out=tr.update(i/30,obs)
            a=float(np.linalg.norm(obs-truth)); b=float(np.linalg.norm(out.position_m-truth))
            raw.append(a); adjusted.append(b)
            if planted:
                planted_raw.append(a); planted_adjusted.append(b)
                if out.contact: tp+=1
                else: fn+=1
            else:
                moving_raw.append(a); moving_adjusted.append(b)
                if out.contact: fp+=1
                else: tn+=1
            if last is not None and planted and last[0] and np.linalg.norm(truth-last[1])<1e-8:
                slips_raw.append(np.linalg.norm(obs-last[2]))
                slips_adjusted.append(np.linalg.norm(out.position_m-last[3]))
            last=(planted,truth,obs,out.position_m)
    def stats(a):
        a=np.asarray(a); return dict(n=len(a),median_cm=float(np.median(a)*100),p95_cm=float(np.percentile(a,95)*100))
    return dict(all_raw=stats(raw),all_adjusted=stats(adjusted),planted_raw=stats(planted_raw),planted_adjusted=stats(planted_adjusted),
        moving_raw=stats(moving_raw),moving_adjusted=stats(moving_adjusted),planted_frame_displacement_raw=stats(slips_raw),
        planted_frame_displacement_adjusted=stats(slips_adjusted),contact_precision=tp/max(1,tp+fp),contact_recall=tp/max(1,tp+fn),
        confusion=dict(tp=tp,fp=fp,fn=fn,tn=tn))
if __name__=='__main__':
    r={'ordinary':run([1601,1602,1603]),'slow_slide':run([1701,1702,1703],True)}
    open('floor-baseline.json','w').write(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r,indent=2))
