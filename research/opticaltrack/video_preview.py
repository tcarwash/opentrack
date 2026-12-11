"""Local recorded-video body landmark source for the standalone preview.

Single-person 2D tracking only; no room calibration or metric pose. Video
timestamps are nominal frame index / declared FPS, not exposure timestamps.
Only explicit regular local files are opened, never cameras or URLs.
"""
from pathlib import Path
import base64
import time
import numpy as np
from zoo_pose import ZooPose, LANDMARKS
from verified_pose import VerifiedPose
from async_inference import LatestInference
from async_pose import AsyncPose
from relative_preview import RelativeDetector,relative_points

IMAGE_EDGES=(
 ('nose','shoulder_midpoint'),('shoulder_midpoint','hip_midpoint'),
 ('left_shoulder','right_shoulder'),('left_hip','right_hip'),
 *[(s+'_'+a,s+'_'+b) for s in ('left','right')
   for a,b in (('shoulder','elbow'),('elbow','wrist'),('shoulder','hip'),
               ('hip','knee'),('knee','ankle'),('ankle','toe'))]
)

def named_points(track):
    p=np.asarray(track.pixels,float); v=np.asarray(track.valid,bool)
    if p.shape!=(33,2) or v.shape!=(33,) or not np.isfinite(p[v]).all():
        raise ValueError('invalid image track')
    out={n:p[i].tolist() for n,i in LANDMARKS.items() if v[i]}
    if v[0]: out['nose']=p[0].tolist()
    for n,a,b in [('shoulder_midpoint',11,12),('hip_midpoint',23,24)]:
        if v[a] and v[b]: out[n]=((p[a]+p[b])/2).tolist()
    return out

class VideoSource:
    def __init__(self,path,*,model_root='.local-models/zoo',mode='verified',limit=1800,playback_rate=1.,detector_factory=None):
        self.path=Path(path).resolve(strict=True)
        if not self.path.is_file(): raise ValueError('regular local video file required')
        if mode not in ('verified','async') or type(limit) is not int or not 1<=limit<=18000 or not np.isfinite(playback_rate) or not .1<=playback_rate<=1.:
            raise ValueError('invalid video options')
        self.mode=mode;self.limit=limit;self.rate=float(playback_rate)
        self.factory=detector_factory or (lambda:ZooPose(model_root))

    def __iter__(self):
        import cv2
        cv2.setNumThreads(2)
        cap=cv2.VideoCapture(str(self.path))
        worker=None
        try:
            if not cap.isOpened(): raise ValueError('unable to open local video')
            fps=float(cap.get(cv2.CAP_PROP_FPS))
            if not np.isfinite(fps) or not 10<=fps<=60:
                raise ValueError('video needs declared 10–60 FPS; constant frame rate assumed')
            relative=None
            if self.mode=='async':
                # Load model before starting the paced clock. The worker owns
                # all subsequent inference; do not change video timestamps.
                model=self.factory()
                worker=LatestInference(lambda:model)
                tracker=AsyncPose(worker,max_age_s=.22,max_gap_s=max(.075,1.5/fps))
            else:
                relative=RelativeDetector(self.factory())
                tracker=VerifiedPose(relative,max_interval=3,max_age_s=.22)
            origin=time.monotonic()
            for i in range(self.limit):
                ok,bgr=cap.read()
                if not ok:
                    if i==0: raise ValueError('video contains no decodable frames')
                    break
                t=i/fps
                if worker: time.sleep(max(0,origin+t/self.rate-time.monotonic()))
                tick=time.perf_counter()
                h,w=bgr.shape[:2]
                if w>640 or h>480:
                    scale=min(640/w,480/h)
                    bgr=cv2.resize(bgr,(max(1,round(w*scale)),max(1,round(h*scale))))
                rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);h,w=rgb.shape[:2]
                if relative:relative.clear()
                track=tracker.update(rgb,t);points=named_points(track)
                inferred=relative_points(relative.latest,track) if relative else {}
                ok,jpeg=cv2.imencode('.jpg',bgr,[cv2.IMWRITE_JPEG_QUALITY,80])
                if not ok: raise RuntimeError('preview encoding failed')
                yield {'mode':'video','sequence':i,'capture_s':t,'calibration_id':None,
                    'calibration_kind':'uncalibrated','camera_count':1,'matched':None,
                    'cameras':[{'id':'video0','capture_s':t,'uncertainty_s':None,'landmarks':points,
                        'width':w,'height':h,'jpeg':base64.b64encode(jpeg).decode('ascii'),
                        'landmark_kind':track.kind,'image_edges':IMAGE_EDGES}],
                    'observations':{},'tracks':{},'edges':IMAGE_EDGES,
                    'relative_body':inferred,
                    'image_track':{'kind':track.kind,'reason':track.reason,
                        'detector_age_s':track.detector_age_s,'count':len(points),'mode':self.mode,'playback_rate':self.rate},
                    'processing_ms':(time.perf_counter()-tick)*1000,'vr_output':False,
                    'clock_note':f'nominal video frame time; {self.rate:g}x requested playback; not sensor exposure'}
        finally:
            cap.release()
            if worker: worker.close()
