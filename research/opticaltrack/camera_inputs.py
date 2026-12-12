"""Explicit local Linux webcam enumeration and preview-only capture.

Arrival timestamps are not exposure timestamps. No implicit camera opening.
"""
from pathlib import Path
import re
import time
import base64
import numpy as np
from zoo_pose import ZooPose
from verified_pose import VerifiedPose
from video_preview import named_points,IMAGE_EDGES
from relative_preview import RelativeDetector,relative_points

DEVICE=re.compile(r'^/dev/video[0-9]+$')
def list_devices():
    rows=[]
    for p in sorted(Path('/dev').glob('video*')):
        if not DEVICE.fullmatch(str(p)):continue
        name=Path('/sys/class/video4linux')/p.name/'name'
        rows.append({'device':str(p),'name':name.read_text().strip() if name.is_file() else p.name})
    return rows

def validate_device(device):
    if not isinstance(device,str) or not DEVICE.fullmatch(device):
        raise ValueError('explicit /dev/videoN required')
    return device

class WebcamSource:
    def __init__(self,device,*,model_root='.local-models/zoo',limit=18000,mode='verified',neural_version=None,max_people=1,body_tiles=False,body_async=False,focus=None,body_regions=False,body_hands=False):
        self.device=validate_device(device)
        if type(limit) is not int or not 1<=limit<=18000:raise ValueError('invalid limit')
        if mode not in ("verified","face","auto","head","body"):raise ValueError("invalid webcam mode")
        if neural_version is not None and (mode!='head' or neural_version not in ('0.2','0.5')):raise ValueError('neural comparison requires head mode')
        if type(max_people) is not int or not 1<=max_people<=4:raise ValueError("invalid max people")
        self.max_people=max_people;self.body_tiles=bool(body_tiles);self.body_async=bool(body_async);self.body_regions=bool(body_regions);self.body_hands=bool(body_hands)
        self.neural_version=neural_version;self.focus=focus
        self.limit=limit;self.root=model_root;self.mode=mode
        from head_target import TargetMailbox
        self.head_target=TargetMailbox() if mode=="head" else None
    def __iter__(self):
        import cv2
        cv2.setNumThreads(2)
        relative=RelativeDetector(ZooPose(self.root)) if self.mode not in ("face","head","body") else None
        tracker=VerifiedPose(relative) if relative else None
        from body_live import BodyLive,flatten,TiledBodyDetector
        body=None;hands=None
        if self.mode=='body':
            def make_body():
                detector=ZooPose(self.root,max_people=self.max_people,robust=True)
                if self.body_regions:
                    from body_regions import RegionBodyDetector
                    detector=RegionBodyDetector(detector)
                if self.body_tiles:detector=TiledBodyDetector(detector,self.max_people)
                return BodyLive(detector,max_people=self.max_people,recover=not self.body_regions,confirm_frames=2)
            if self.body_async:
                from async_body import AsyncBody,BodyWorker
                from async_inference import LatestInference
                body=AsyncBody(LatestInference(lambda:BodyWorker(make_body())))
            else:body=make_body()
            if self.body_hands:
                from async_hands import AsyncHands,HandWorker
                from async_inference import LatestInference
                from hand_live import HandLive
                hands=AsyncHands(LatestInference(lambda:HandWorker(HandLive())))
        from face_preview import FacePreview
        face=FacePreview() if self.mode in ("face","auto") else None
        from head_preview import HeadPreview
        head=HeadPreview() if self.mode=="head" else None
        neural=None
        if self.neural_version:
            from neural_head import NeuralHead
            from head_fusion import compare
            neural=NeuralHead(self.neural_version)
        from head_motion import HeadMotion,LiveRates
        motion=HeadMotion() if head else None;rates=LiveRates()
        from head_translation import TranslationMotion
        translation=TranslationMotion() if head else None
        from camera_focus import FocusLock,SharpnessMonitor
        lock=FocusLock(self.device,self.focus) if self.focus is not None else None
        sharpness=SharpnessMonitor()
        cap=cv2.VideoCapture(self.device,cv2.CAP_V4L2)
        try:
            if not cap.isOpened():raise RuntimeError('unable to open selected webcam')
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,640);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
            cap.set(cv2.CAP_PROP_FPS,30);cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
            if lock:lock.start()
            origin=time.monotonic()
            for i in range(self.limit):
                ok,bgr=cap.read();t=time.monotonic()-origin
                if not ok:raise RuntimeError('webcam read failed')
                tick=time.perf_counter()
                h,w=bgr.shape[:2]
                scale=min(1.,640/w,480/h)
                if scale<1:bgr=cv2.resize(bgr,(round(w*scale),round(h*scale)))
                h,w=bgr.shape[:2];rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                points={};inferred={};people=[];hand_preview=None;image_edges=IMAGE_EDGES;box=None;head_pose=None;head_motion=None;head_translation=None;head_comparison=None;head_score=None;kind="unavailable";reason="no_face";age=None
                if body:
                    people=body.update(rgb,t);points,image_edges=flatten(people)
                    kind=('body_flow' if self.body_async else 'body_landmarks') if points else 'delayed_body_only' if people else 'unavailable'
                    reason=('bounded_async_body' if points else 'delayed_skeleton_only' if people else body.state) if self.body_async else ('current_body_detections' if people else 'no_body_detected')
                if hands:hand_preview=hands.update(rgb,t,people)
                if tracker:
                    relative.clear();track=tracker.update(rgb,t);points=named_points(track)
                    inferred=relative_points(relative.latest,track)
                    kind=track.kind;reason=track.reason;age=track.detector_age_s
                if face and not points:
                    box=face.infer(rgb)
                    if box is not None:
                        x,y,a,b=box;points={"face_center":[x+a/2,y+b/2]}
                        kind="face_region";reason="single_frontal_face_candidate"
                    elif not tracker:reason="no_unique_face"
                if head:
                    request=self.head_target.take(i)
                    target=(request[1]*w,request[2]*h) if request else None
                    result=head.infer(rgb,t,target=target)
                    if result is not None:
                        box=result['box'];points=result['points'];head_pose=result['orientation'];head_score=result['score']
                        if neural:
                            n=neural.infer(rgb,box,1.2 if self.neural_version=='0.5' else 1.0)
                            head_comparison=compare(head_pose,n,box)
                            head_comparison['neural']=n
                        kind='head_landmarks';reason='inferred_orientation' if head_pose else 'orientation_unavailable'
                    else:reason=head.selection.state
                    head_motion=motion.update(t,head_pose['R'] if head_pose else None,new_target=head.selection.state=='acquired')
                    head_translation=translation.update(t,head_pose if head_motion else None,head.selection.generation)
                ok,jpeg=cv2.imencode('.jpg',bgr,[cv2.IMWRITE_JPEG_QUALITY,80])
                if not ok:raise RuntimeError('JPEG failure')
                quality=sharpness.update(rgb)
                processing=(time.perf_counter()-tick)*1000
                diagnostics=rates.update(t,processing,head_motion is not None if head else bool(points))
                diagnostics.update(quality);diagnostics["manual_focus"]=self.focus
                yield {'mode':'webcam','sequence':i,'capture_s':t,'calibration_id':None,
                  'calibration_kind':'uncalibrated','camera_count':1,'matched':None,
                  'cameras':[{'id':self.device,'capture_s':t,'uncertainty_s':None,'landmarks':points,
                      'width':w,'height':h,'jpeg':base64.b64encode(jpeg).decode(),
                      'landmark_kind':kind,'image_edges':image_edges,'people':people,'hand_preview':hand_preview,'face_box':box,'head_pose':head_pose,'head_motion':head_motion,'head_translation':head_translation,'head_comparison':head_comparison,'head_boxes':head.candidate_boxes if head else []}],
                  'observations':{},'tracks':{},'edges':IMAGE_EDGES,'relative_body':inferred,'vr_output':False,
                  'image_track':{'kind':kind,'reason':reason,'count':len(points),
                     'mode':self.mode,'detector_age_s':age,'person_count':len(people) if body else None,'body_async_stats':body.worker.stats if self.body_async and body else None,'body_async_diagnostics':body.diagnostics if self.body_async and body else None,'body_recovery_attempts':body.recovery_attempts if body else None,'body_recovery_accepted':body.recovery_accepted if body else None,'head_score':head_score,'head_candidates':head.candidate_count if head else None,'head_selection':head.selection.state if head else None,'head_target_epoch':head.selection.generation if head else None},
                  'processing_ms':processing,'live_diagnostics':diagnostics,
                  'clock_note':'host arrival time; not exposure time'}
        finally:
            try:
                if lock:lock.close()
            finally:
                cap.release()
                try:
                    if hands:hands.close()
                finally:
                    if self.body_async and body:body.close()
