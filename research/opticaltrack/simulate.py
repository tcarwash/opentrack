"""Deterministic detector-observation simulator; not a rendered image benchmark."""
import argparse
import json
import numpy as np
from spatial import Camera, JointObservation, reconstruct_skeleton

JOINTS = {
    'head':(0,1.70,0), 'neck':(0,1.48,0), 'pelvis':(0,.92,0),
    'left_shoulder':(-.20,1.43,0), 'right_shoulder':(.20,1.43,0),
    'left_elbow':(-.40,1.18,0), 'right_elbow':(.40,1.18,0),
    'left_wrist':(-.46,.94,0), 'right_wrist':(.46,.94,0),
    'left_hip':(-.13,.92,0), 'right_hip':(.13,.92,0),
    'left_knee':(-.14,.50,0), 'right_knee':(.14,.50,0),
    'left_ankle':(-.14,.08,0), 'right_ankle':(.14,.08,0),
    'left_toe':(-.14,.04,-.15), 'right_toe':(.14,.04,-.15),
}


def rig(n):
    k=np.array([[620.,0,320],[0,620.,240],[0,0,1]])
    cameras=[]
    for i in range(n):
        theta=2*np.pi*i/max(n,3)
        center=np.array([3*np.sin(theta),1.4,-3*np.cos(theta)])
        forward=np.array([0,.95,0])-center
        forward/=np.linalg.norm(forward)
        right=np.cross(forward,[0,1.,0]); right/=np.linalg.norm(right)
        down=np.cross(forward,right)
        r=np.array([right,down,forward])
        cameras.append(Camera(f'cam{i}',k,r,-r@center))
    return cameras


def skeleton(t):
    output={}
    for name,p in JOINTS.items():
        x=np.array(p)+[.28*np.sin(t*1.8),0,.20*np.cos(t*1.3)]
        if 'wrist' in name or 'elbow' in name:
            side=1 if 'right' in name else -1
            x+= [side*.10*np.sin(t*3),.20*np.sin(t*3+side),.17*np.cos(t*3+side)]
        output[name]=x
    return output


def benchmark(n, depth_ids=(), *, frames=120, seed=42, noise_px=1.2, depth_noise=.025,
              dropout=.12, outlier=.03, skew_s=0., depth_blend=.5):
    rng=np.random.default_rng(seed)
    depth_rng=np.random.default_rng(seed+1)
    cams=rig(n); errors=[]; kinds={}; missing=0; total=frames*len(JOINTS)
    for i in range(frames):
        t=i/30
        truth=skeleton(t); observations={}
        for name,x in truth.items():
            points=[]
            for j,c in enumerate(cams):
                # Capture at different times to model motion under clock skew.
                ts=t+j*skew_s
                sample=skeleton(ts)[name] if skew_s else x
                uv,z=c.project(sample)
                if rng.random()<dropout or not (0<=uv[0]<640 and 0<=uv[1]<480):
                    continue
                uv+=rng.normal(0,noise_px,2)
                if rng.random()<outlier:
                    uv+=rng.normal(0,60,2)
                depth_error=depth_rng.normal(0,depth_noise)
                if depth_rng.random()<outlier:
                    depth_error+=.5
                d=z+depth_error if j in depth_ids else None
                points.append(JointObservation(c,tuple(uv),ts,depth_m=d,depth_sigma_m=depth_noise))
            observations[name]=points
        for name,est in reconstruct_skeleton(observations,depth_blend=depth_blend).items():
            if est is None:
                missing+=1
                continue
            errors.append(float(np.linalg.norm(est.position_m-truth[name])))
            kinds[est.kind]=kinds.get(est.kind,0)+1
    return {'cameras':n,'depth_cameras':list(depth_ids),'frames':frames,'seed':seed,
            'coverage':(total-missing)/total,'median_error_cm':float(np.median(errors)*100) if errors else None,
            'p95_error_cm':float(np.percentile(errors,95)*100) if errors else None,
            'max_error_cm':float(max(errors)*100) if errors else None,'observations':kinds,
            'noise_px':noise_px,'depth_noise_m':depth_noise,'dropout':dropout,'outlier':outlier,'skew_s':skew_s,'depth_blend':depth_blend}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames',type=int,default=120)
    parser.add_argument('--seed',type=int,default=42)
    a=parser.parse_args()
    if a.frames<=0: parser.error('frames must be positive')
    cases=[(1,()),(1,(0,)),(2,()),(3,()),(4,()),(2,(0,)),(3,(0,)),(3,(0,1))]
    print(json.dumps([benchmark(n,d,frames=a.frames,seed=a.seed) for n,d in cases]+
        [benchmark(3,(),frames=a.frames,seed=a.seed,skew_s=.020),
         benchmark(3,(0,),frames=a.frames,seed=a.seed,depth_blend=0.)],indent=2))

if __name__=='__main__': main()
