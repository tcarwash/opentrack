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
    def __init__(self,device,*,model_root='.local-models/zoo',limit=18000):
        self.device=validate_device(device)
        if type(limit) is not int or not 1<=limit<=18000:raise ValueError('invalid limit')
        self.limit=limit;self.root=model_root
    def __iter__(self):
        import cv2
        cv2.setNumThreads(2)
        relative=RelativeDetector(ZooPose(self.root));tracker=VerifiedPose(relative)
        cap=cv2.VideoCapture(self.device,cv2.CAP_V4L2)
        try:
            if not cap.isOpened():raise RuntimeError('unable to open selected webcam')
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,640);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
            origin=time.monotonic()
            for i in range(self.limit):
                ok,bgr=cap.read();t=time.monotonic()-origin
                if not ok:raise RuntimeError('webcam read failed')
                tick=time.perf_counter()
                h,w=bgr.shape[:2]
                scale=min(1.,640/w,480/h)
                if scale<1:bgr=cv2.resize(bgr,(round(w*scale),round(h*scale)))
                h,w=bgr.shape[:2];rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                relative.clear();track=tracker.update(rgb,t);points=named_points(track)
                inferred=relative_points(relative.latest,track)
                ok,jpeg=cv2.imencode('.jpg',bgr)
                if not ok:raise RuntimeError('JPEG failure')
                yield {'mode':'webcam','sequence':i,'capture_s':t,'calibration_id':None,
                  'calibration_kind':'uncalibrated','camera_count':1,'matched':None,
                  'cameras':[{'id':self.device,'capture_s':t,'uncertainty_s':None,'landmarks':points,
                      'width':w,'height':h,'jpeg':base64.b64encode(jpeg).decode(),
                      'landmark_kind':track.kind,'image_edges':IMAGE_EDGES}],
                  'observations':{},'tracks':{},'edges':IMAGE_EDGES,'relative_body':inferred,'vr_output':False,
                  'image_track':{'kind':track.kind,'reason':track.reason,'count':len(points),
                     'mode':'verified','detector_age_s':track.detector_age_s},
                  'processing_ms':(time.perf_counter()-tick)*1000,
                  'clock_note':'host arrival time; not exposure time'}
        finally:cap.release()
