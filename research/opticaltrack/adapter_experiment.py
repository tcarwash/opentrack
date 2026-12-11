"""Train on synthetic sessions, choose threshold on validation, report held-out tests."""
import argparse
import json
import numpy as np
from adapters import FeatureHistory,train,hand_gate,FEATURES
from spatial import JointObservation,reconstruct_skeleton
from simulate import rig,skeleton,JOINTS


def motion(t,profile):
    # Different speed, phase, yaw and body height across sessions.
    scale,phase,yaw,height=profile
    a=yaw*np.sin(t*.8+phase)
    r=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
    return {n:r@(p-[0,.92,0])+[0,.92+height*np.sin(t*2.1+phase),0]
            for n,p in skeleton(t*scale+phase).items()}


def observation_session(seed,n,depth_ids,frames=90,stress=False,burst=False):
    rng=np.random.default_rng(seed); cams=rig(n)
    profile=(rng.uniform(.7,2.4 if stress else 1.6),rng.uniform(0,6),
             rng.uniform(.1,.7),rng.uniform(.05,.25 if stress else .15))
    noise=rng.uniform(.8,2.4 if stress else 1.7)
    bad=rng.uniform(.03,.075 if stress else .05)
    for i in range(frames):
        t=i/30; truth=motion(t,profile); obs={}
        for name,p in truth.items():
            obs[name]=[]
            for j,c in enumerate(cams):
                uv,z=c.project(p)
                if rng.random()<.15 or not (0<=uv[0]<640 and 0<=uv[1]<480): continue
                if burst and 25<=i%90<35 and (name.endswith("wrist") or name.endswith("ankle")): continue
                uv+=rng.normal(0,noise,2)
                if rng.random()<bad: uv+=rng.normal(0,45,2)
                d=z+rng.normal(0,.025) if j in depth_ids else None
                if d is not None and rng.random()<bad: d+=rng.choice([-1,1])*rng.uniform(.2,.7)
                obs[name].append(JointObservation(c,tuple(uv),t,depth_m=d))
        estimates=reconstruct_skeleton(obs,depth_blend=0.)
        yield t,truth,estimates


def session(seed,n,depth_ids,frames=90,stress=False):
    history=FeatureHistory(); x=[]; err=[]
    for t,truth,estimates in observation_session(seed,n,depth_ids,frames,stress):
        f=history.update(t,estimates)
        for name,row in f.items():
            x.append(row); err.append(np.linalg.norm(estimates[name].position_m-truth[name]))
    return np.asarray(x).reshape(-1,len(FEATURES)),np.asarray(err),frames*len(JOINTS)


def dataset(seeds,frames,stress=False):
    rows=[]; errors=[]; total=0
    for seed in seeds:
        # Two distinct rigs per split; no frames from a session cross splits.
        for n,d in [(1,(0,)),(3,(0,))]:
            x,e,t=session(seed*10+n,n,d,frames,stress)
            rows.append(x); errors.append(e); total+=t
    return np.concatenate(rows),np.concatenate(errors),total


def metrics(e,accept,total):
    selected=e[accept]; bad=e>.10; good=~bad
    return {'coverage':float(len(selected)/total),'accepted':int(len(selected)),
            'gross_errors':int(np.sum(selected>.10)),
            'gross_error_rate':float(np.mean(selected>.10)) if len(selected) else None,
            'good_retained':float(np.sum(accept&good)/max(1,np.sum(good))),
            'bad_rejected':float(np.sum(~accept&bad)/max(1,np.sum(bad))),
            'median_cm':float(np.median(selected)*100) if len(selected) else None,
            'p95_cm':float(np.percentile(selected,95)*100) if len(selected) else None,
            'max_cm':float(np.max(selected)*100) if len(selected) else None}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--frames',type=int,default=90)
    p.add_argument('--model',default='synthetic-reliability-model.json'); p.add_argument('--report',default='adapter-baseline.json')
    a=p.parse_args()
    if a.frames<5: p.error('at least five frames required')
    train_seeds=[1,2,3,4,5,6]; val_seeds=[11,12,13]; test_seeds=[21,22,23,24]; stress_seeds=[31,32,33]
    x,e,_=dataset(train_seeds,a.frames)
    m=train(x,e>.10)
    v,ve,vt=dataset(val_seeds,a.frames)
    scores=m.score(v)
    # Threshold selected on validation only: maximize gross error rejection
    # subject to retaining at least 95% of good observations.
    choices=[]
    for threshold in np.linspace(.05,.99,95):
        q=metrics(ve,scores<threshold,vt)
        if q['good_retained']>=.95: choices.append((q['bad_rejected'],q['good_retained'],threshold))
    m.threshold=float(max(choices)[2]) if choices else 1.
    m.save(a.model)
    report={'features':list(FEATURES),'frames_per_session':a.frames,'train_seeds':train_seeds,
            'validation_seeds':val_seeds,'test_seeds':test_seeds,'stress_seeds':stress_seeds,
            'training_rows':len(x),'training_bad':int(np.sum(e>.10)), 'threshold':m.threshold,'sets':{}}
    for label,seeds,stress in [('held_out',test_seeds,False),('stress',stress_seeds,True)]:
        xx,ee,tt=dataset(seeds,a.frames,stress)
        report['sets'][label]={'raw':metrics(ee,np.ones(len(ee),bool),tt),
                               'hand_gate':metrics(ee,hand_gate(xx),tt),
                               'learned_gate':metrics(ee,m.accepts(xx),tt)}
    open(a.report,'w').write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
