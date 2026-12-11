"""Personal calibration and separate evaluation with multiple morphologies."""
import json
import time
import numpy as np
from biomechanics import Morphology,articulated_pose,included_angle
from simulate import rig
from spatial import JointObservation,reconstruct_skeleton
from kinematic_fit import calibrate,fit
from skeleton_prior import EDGES

def body_for(seed):
    rng=np.random.default_rng(seed)
    base=Morphology()
    return Morphology(torso=base.torso*rng.uniform(.83,1.18),
      shoulder_width=base.shoulder_width*rng.uniform(.82,1.20),hip_width=base.hip_width*rng.uniform(.8,1.2),
      upper_arm=tuple(np.asarray(base.upper_arm)*rng.uniform(.82,1.18,2)),
      forearm=tuple(np.asarray(base.forearm)*rng.uniform(.82,1.18,2)),
      thigh=tuple(np.asarray(base.thigh)*rng.uniform(.86,1.14,2)),
      shank=tuple(np.asarray(base.shank)*rng.uniform(.86,1.14,2)),
      foot=tuple(np.asarray(base.foot)*rng.uniform(.85,1.15,2)),
      neck_head=base.neck_head*rng.uniform(.85,1.15))

def observations(body,family,seed,n,depth,frames,stress=False):
    rng=np.random.default_rng(seed); cams=rig(n)
    for i in range(frames):
        t=i/30
        truth=articulated_pose(t*(1.7 if stress else 1.)+.2,body,family)
        obs={}
        for name,p in truth.items():
            obs[name]=[]
            for j,c in enumerate(cams):
                uv,z=c.project(p)
                if rng.random()<(.18 if stress else .05) or not (0<=uv[0]<640 and 0<=uv[1]<480): continue
                if stress and 20<=i%60<28 and 'wrist' in name and j!=0: continue
                uv+=rng.normal(0,1.8 if stress else .8,2)
                if stress and rng.random()<.055: uv+=rng.normal(0,40,2)
                d=z+rng.normal(0,.035) if j in depth else None
                if d is not None and stress and rng.random()<.055: d+=rng.choice([-1,1])*.35
                obs[name].append(JointObservation(c,tuple(uv),t,depth_m=d))
        yield truth,reconstruct_skeleton(obs,depth_blend=0.)

def run():
    results={}
    for family in ('reach','step','squat'):
        raw=[]; constrained=[]; bone_raw=[]; bone_fit=[]; angles_raw=[]; angles_fit=[]; times=[]; profiles=[]
        for seed in (101,202,303):
            body=body_for(seed)
            # Calibrate using a separate clean four-view reach sequence, not
            # evaluation truth. Other families and noisy sessions are held out.
            prior=calibrate(e for _,e in observations(body,'reach',seed+1000,4,(),36))
            profiles.append(len(prior))
            for truth,es in observations(body,family,seed+2000,3,(0,),60,True):
                t=time.perf_counter_ns(); adjusted=fit(es,prior); times.append((time.perf_counter_ns()-t)/1e6)
                for n,a in adjusted.items():
                    raw.append(np.linalg.norm(es[n].position_m-truth[n]))
                    constrained.append(np.linalg.norm(a.position_m-truth[n]))
                for a,b in EDGES:
                    if a not in adjusted or b not in adjusted: continue
                    length=np.linalg.norm(truth[a]-truth[b])
                    bone_raw.append(abs(np.linalg.norm(es[a].position_m-es[b].position_m)-length))
                    bone_fit.append(abs(np.linalg.norm(adjusted[a].position_m-adjusted[b].position_m)-length))
                for side in ('left','right'):
                    for nodes in (('shoulder','elbow','wrist'),('hip','knee','ankle')):
                        ns=[side+'_'+n for n in nodes]
                        if any(n not in adjusted for n in ns): continue
                        target=included_angle(*(truth[n] for n in ns))
                        a=included_angle(*(es[n].position_m for n in ns))
                        b=included_angle(*(adjusted[n].position_m for n in ns))
                        if None not in (target,a,b):
                            angles_raw.append(abs(a-target)); angles_fit.append(abs(b-target))
        def stats(values,scale=100):
            a=np.asarray(values)
            return {'count':len(a),'median':float(np.median(a)*scale),'p95':float(np.percentile(a,95)*scale),
                    'max':float(np.max(a)*scale)}
        results[family]={'profile_edges':profiles,'raw_cm':stats(raw),'fitted_cm':stats(constrained),
            'raw_gross':int(np.sum(np.array(raw)>.10)),'fitted_gross':int(np.sum(np.array(constrained)>.10)),
            'raw_bone_cm':stats(bone_raw),'fitted_bone_cm':stats(bone_fit),
            'raw_angle_deg':stats(angles_raw,180/np.pi),'fitted_angle_deg':stats(angles_fit,180/np.pi),
            'fit_median_ms':float(np.median(times))}
    return results
if __name__=='__main__':
    r=run()
    open('articulated-baseline.json','w').write(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r,indent=2))
