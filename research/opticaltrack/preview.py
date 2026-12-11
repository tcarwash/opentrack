"""Local standalone preview: synthetic cameras, local video or metric replay, never live hardware.

HTTP is loopback-only, read-only, and serves only two fixed routes. No camera
discovery, file upload, network streaming or VR output. Snapshot publication
is atomic; the producer does not block on slow browser clients.
"""
import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock, Thread
import time

import numpy as np
from biomechanics import articulated_pose
from calibration import Calibration,CalibratedCamera
from pipeline import Pipeline
from replay import read_recording
from simulate import rig
from skeleton_prior import EDGES
from standalone_demo import palette,render,detect
from temporal import TemporalTracker

MAX_REPLAY_FRAMES=18000

def snapshot(frame,calibration,sequence,mode,cameras,processing_ms):
    observations={n:{'p':e.position_m.tolist(),'capture_s':e.capture_s,
        'cameras':list(e.camera_ids),'kind':e.kind} for n,e in frame.observations.items() if e is not None}
    tracks={n:{'p':o.position_m.tolist(),'kind':o.kind,
        'last_observation_s':o.last_observation_s} for n,o in frame.tracks.items() if o is not None}
    return {'mode':mode,'sequence':sequence,'capture_s':frame.capture_s,
        'calibration_id':calibration.id,'calibration_kind':'synthetic' if mode=='synthetic' else 'recorded',
        'camera_count':len(calibration.cameras),'matched':list(frame.cameras),
        'cameras':cameras,'observations':observations,'tracks':tracks,'edges':EDGES,
        'processing_ms':processing_ms,'vr_output':False,
        'clock_note':'simulated 30 Hz capture; preview may run slower' if mode=='synthetic' else 'recorded session-relative capture time'}

class SyntheticSource:
    def __init__(self,count=4):
        import cv2
        cv2.setNumThreads(2)
        self.cal=Calibration([CalibratedCamera(c,640,480) for c in rig(count)])
        self.pipeline=Pipeline(self.cal,'cam0')
        self.colors=palette(articulated_pose(0).keys()); self.rng=np.random.default_rng(3301)
    def __iter__(self):
        import cv2
        i=0
        while True:
            tick=time.perf_counter()
            t=i/30; cameras=[]
            for j,c in enumerate(self.cal.cameras):
                cid=c.camera.camera_id
                skew=j*.001 if i%17 else j*.006
                ts=t+skew
                image=render(c,articulated_pose(ts),self.colors,self.rng,.07)
                landmarks=detect(image,self.colors)
                self.pipeline.push(cid,i,ts,landmarks,uncertainty_s=.001,timestamp_kind='synthetic_exposure')
                ok,jpeg=cv2.imencode('.jpg',cv2.cvtColor(image,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,72])
                if not ok: raise RuntimeError('preview JPEG encoding failed')
                cameras.append({'id':cid,'capture_s':ts,'uncertainty_s':.001,
                    'landmarks':{n:list(p.pixel) for n,p in landmarks.items()},
                    'width':c.width,'height':c.height,
                    'jpeg':base64.b64encode(jpeg).decode('ascii')})
            result=self.pipeline.step()
            yield snapshot(result,self.cal,i,'synthetic',cameras,(time.perf_counter()-tick)*1000)
            i+=1

class ReplaySource:
    def __init__(self,calibration_path,recording_path):
        self.cal=Calibration.load(calibration_path)
        self.frames=[]
        for t,e in read_recording(recording_path,calibration_id=self.cal.id):
            if len(self.frames)>=MAX_REPLAY_FRAMES: raise ValueError('replay too long')
            self.frames.append((t,e))
        if not self.frames: raise ValueError('empty replay')
    def __iter__(self):
        from pipeline import PipelineFrame
        tracker=TemporalTracker()
        for i,(t,e) in enumerate(self.frames):
            tick=time.perf_counter()
            # Replay records contributing camera IDs, not matched groups or raw images.
            cameras=[{'id':c.camera.camera_id,'width':c.width,'height':c.height,
                      'capture_s':None,'uncertainty_s':None,'landmarks':{},'jpeg':None}
                     for c in self.cal.cameras]
            f=PipelineFrame(t,(),e,tracker.update(t,e))
            row=snapshot(f,self.cal,i,'replay',cameras,(time.perf_counter()-tick)*1000)
            row['matched']=None
            yield row

class Publisher:
    def __init__(self,source,*,period=.1):
        self.source=source; self.period=period; self.lock=Lock(); self.stop=Event()
        self.payload=b'{"status":"starting"}'; self.thread=Thread(target=self.run,daemon=True)
    def publish(self,row):
        row=dict(row); row['status']='running'; row['published_monotonic_s']=time.monotonic()
        payload=json.dumps(row,separators=(',',':'),allow_nan=False).encode()
        with self.lock: self.payload=payload
    def run(self):
        last=None; due=time.monotonic(); iterator=iter(self.source)
        try:
            for row in iterator:
                if last is not None:
                    delta=row['capture_s']-last if row['mode'] in ('replay','video','multi_video') else self.period
                    if row['mode']=='video': delta/=row['image_track']['playback_rate']
                    due+=max(0.,delta)
                    if self.stop.wait(max(0.,due-time.monotonic())): return
                if self.stop.is_set(): return
                self.publish(row); last=row['capture_s']
            with self.lock:
                row=json.loads(self.payload); row['status']='ended'; self.payload=json.dumps(row).encode()
        except Exception as exc:
            with self.lock: self.payload=json.dumps({'status':'error','error':str(exc)}).encode()
        finally:
            close=getattr(iterator,'close',None)
            if close: close()
    def read(self):
        with self.lock: return self.payload
    def close(self):
        self.stop.set()
        if self.thread.is_alive(): self.thread.join(3.)

def server_for(publisher,port=0):
    page=Path(__file__).with_name('preview.html').read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get('Host') not in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'):
                self.send_error(403); return
            if self.path=='/': payload,kind=page,'text/html; charset=utf-8'
            elif self.path=='/snapshot': payload,kind=publisher.read(),'application/json'
            else: self.send_error(404); return
            self.send_response(200); self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(payload)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers(); self.wfile.write(payload)
        def log_message(self,*args): pass
    return ThreadingHTTPServer(('127.0.0.1',port),Handler)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',type=int,default=8769); p.add_argument('--cameras',type=int,choices=(2,3,4),default=4)
    p.add_argument('--calibration'); p.add_argument('--recording')
    p.add_argument('--webcam'); p.add_argument('--list-cameras',action='store_true'); p.add_argument('--multi-video'); p.add_argument('--video'); p.add_argument('--model-root',default='.local-models/zoo')
    p.add_argument('--video-mode',choices=('verified','async'),default='verified')
    p.add_argument('--video-limit',type=int,default=1800)
    p.add_argument('--video-rate',type=float,default=1.,help='offline playback rate, 0.1–1; nominal video timestamps unchanged')
    a=p.parse_args()
    if bool(a.calibration)!=bool(a.recording): p.error('replay requires calibration and recording')
    if a.list_cameras:
        from camera_inputs import list_devices
        print(json.dumps(list_devices(),indent=2));return
    if sum(bool(v) for v in (a.video,a.recording,a.webcam,a.multi_video))>1:p.error('choose one source')
    if a.webcam:
        from camera_inputs import WebcamSource
        source=WebcamSource(a.webcam,model_root=a.model_root,limit=a.video_limit)
    elif a.multi_video:
        from multi_video import MultiVideoSource
        source=MultiVideoSource(a.multi_video,model_root=a.model_root,limit=a.video_limit)
    elif a.video:
        from video_preview import VideoSource
        source=VideoSource(a.video,model_root=a.model_root,mode=a.video_mode,limit=a.video_limit,playback_rate=a.video_rate)
    else: source=ReplaySource(a.calibration,a.recording) if a.recording else SyntheticSource(a.cameras)
    publisher=Publisher(source); server=server_for(publisher,a.port)
    publisher.thread.start()
    print(f'OpticalTrack preview: http://127.0.0.1:{server.server_port} (local only)',flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close(); publisher.close()
if __name__=='__main__': main()
