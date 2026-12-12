"""Optional OpenCV Zoo pose backend with pinned, locally supplied assets.

Upstream wrappers and weights are not redistributed. No camera, network, or
audio access. Body-relative model landmarks remain inferred, not world poses.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import importlib.util
import numpy as np
from model_inference import check_rgb

REVISION='48b10fa505aeb51fbd127fc60a5c660040e823b7'
WEIGHTS={
 'person_detection_mediapipe_2023mar.onnx':'47fd5599d6fa17608f03e0eb0ae230baa6e597d7e8a2c8199fe00abea55a701f',
 'pose_estimation_mediapipe_2023mar.onnx':'9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f',
}
SCRIPTS={
 'mp_persondet.py':'e530a8ebc3c218376d5dd1c13aa8ed39a850fac4dbcd6928144746b33477b9c7',
 'mp_pose.py':'7e1953d1fb848c64fd3b44277e615e273e7fb2f325f7633eb9c1e32948d45e67',
}
LANDMARKS={'left_shoulder':11,'right_shoulder':12,'left_elbow':13,'right_elbow':14,
           'left_wrist':15,'right_wrist':16,'left_hip':23,'right_hip':24,
           'left_knee':25,'right_knee':26,'left_ankle':27,'right_ankle':28,
           'left_toe':31,'right_toe':32}

@dataclass(frozen=True)
class PoseObservation:
    pixels: np.ndarray   # 33 x 4: x, y, visibility, presence
    relative_body: np.ndarray  # inferred model coordinates; no metric world claim
    confidence: float

def semantic_pixels(pixels,threshold=.5):
    """Select detector landmarks; midpoints are derived 2D proxies.

    Do not treat the nose as the anatomical head center, or the shoulder
    midpoint as an anatomical neck joint. They are explicitly named proxies.
    """
    p=np.asarray(pixels,dtype=float)
    if p.shape!=(33,4) or not np.isfinite(p).all() or not 0<=threshold<=1:
        raise ValueError('invalid landmarks')
    if np.any((p[:,2:]<0)|(p[:,2:]>1)): raise ValueError('invalid confidence')
    out={n:p[i].copy() for n,i in LANDMARKS.items() if min(p[i,2:])>=threshold}
    for n,a,b in [('shoulder_midpoint',11,12),('hip_midpoint',23,24)]:
        if min(p[a,2:].min(),p[b,2:].min())>=threshold:
            out[n]=np.r_[(p[a,:2]+p[b,:2])/2,np.minimum(p[a,2:],p[b,2:])]
    if min(p[0,2:])>=threshold: out['nose']=p[0].copy()
    return out

def _load_local(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None: raise ImportError(str(path))
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module

class ZooPose:
    def __init__(self,root,*,max_people=1,robust=False):
        if type(max_people) is not int or not 1<=max_people<=4:raise ValueError("max_people must be 1–4")
        self.max_people=max_people;self.robust=bool(robust);self.diagnostics={}
        root=Path(root)
        if (root/'revision.txt').read_text().strip()!=REVISION:
            raise ValueError('unverified upstream revision')
        for name,digest in (WEIGHTS|SCRIPTS).items():
            with (root/name).open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=digest: raise ValueError('asset digest mismatch: '+name)
        # Local scripts must come from the explicitly pinned trusted upstream.
        detector=_load_local(root/'mp_persondet.py','opticaltrack_zoo_person')
        pose=_load_local(root/'mp_pose.py','opticaltrack_zoo_pose')
        self.det=detector.MPPersonDet(str(root/'person_detection_mediapipe_2023mar.onnx'))
        self.pose=pose.MPPose(str(root/'pose_estimation_mediapipe_2023mar.onnx'))

    def infer(self,rgb):
        import cv2
        bgr=cv2.cvtColor(check_rgb(rgb),cv2.COLOR_RGB2BGR)
        return self.infer_regions(bgr,self.det.infer(bgr))

    def infer_regions(self,bgr,people):
        import cv2
        out=[];self.accepted_regions=[]
        dark=self.robust and float(bgr.mean())<85.
        enhanced=cv2.convertScaleAbs(bgr,alpha=1.8) if dark else bgr
        self.diagnostics={'localizers':len(people),'pose_attempts':0,'pose_rejected':0,'pose_recovered':0,'low_light':bool(dark)}
        # Keep the original detector and score thresholds. Widen only the
        # pose ROI; never claim new landmarks solely from an old detection.
        for person in people[:self.max_people]:
            options=[(enhanced,1.2),(bgr,1.)] if dark else [(bgr,1.),(bgr,1.2)] if self.robust else [(bgr,1.)]
            for i,(image,scale) in enumerate(options):
                q=person.copy()
                q[6:8]=q[4:6]+scale*(q[6:8]-q[4:6])
                self.diagnostics['pose_attempts']+=1
                r=self.pose.infer(image,q)
                if r is None:
                    self.diagnostics['pose_rejected']+=1;continue
                _,screen,body,_,_,confidence=r
                pixels=np.asarray(screen[:33,[0,1,3,4]],dtype=float)
                relative=np.asarray(body[:33],dtype=float)
                if pixels.shape!=(33,4) or relative.shape!=(33,3) or not np.isfinite(pixels).all() or not np.isfinite(relative).all() or not np.isfinite(confidence):
                    self.diagnostics['pose_rejected']+=1;continue
                obs=PoseObservation(pixels,relative,float(confidence))
                if self.robust:
                    from body_live import convert
                    if convert(obs,bgr.shape[1],bgr.shape[0]) is None:
                        self.diagnostics['pose_rejected']+=1;continue
                out.append(obs)
                self.accepted_regions.append(np.asarray(person,float).copy())
                self.diagnostics['pose_recovered']+=int(i>0)
                break
        return out

if __name__=='__main__':
    import argparse,json,time,cv2
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('.local-models/zoo'))
    p.add_argument('--image',type=Path,required=True); p.add_argument('--runs',type=int,default=5)
    a=p.parse_args()
    if not 1<=a.runs<=100: p.error('invalid runs')
    cv2.setNumThreads(2)
    image=cv2.imread(str(a.image))
    if image is None: raise ValueError('image not found')
    rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB); model=ZooPose(a.root); times=[]; result=[]
    for _ in range(a.runs):
        t=time.perf_counter_ns(); result=model.infer(rgb); times.append((time.perf_counter_ns()-t)/1e6)
    print(json.dumps({'revision':REVISION,'image_shape':list(rgb.shape),'runs':a.runs,
       'people_last':len(result),'landmarks':len(result[0].pixels) if result else 0,
       'semantic_landmarks':sorted(semantic_pixels(result[0].pixels)) if result else [],
       'median_ms':float(np.median(times)),'p95_ms':float(np.percentile(times,95)),
       'kind':'image landmarks and inferred body-relative coordinates'},indent=2))
    if not result: raise SystemExit(1)
