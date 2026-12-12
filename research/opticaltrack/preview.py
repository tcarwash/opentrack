"""Local standalone preview: synthetic cameras, local video or metric replay, never live hardware.

HTTP is loopback-only, read-only, and serves only two fixed routes. No camera
discovery, file upload, network streaming or VR output. Snapshot publication
is atomic; the producer does not block on slow browser clients.
"""
import argparse
import base64
import json
import secrets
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
from anatomy_session import AnatomySession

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
    def __init__(self,count=4,anatomy=False):
        import cv2
        cv2.setNumThreads(2)
        self.cal=Calibration([CalibratedCamera(c,640,480) for c in rig(count)])
        self.pipeline=Pipeline(self.cal,'cam0')
        self.anatomy=AnatomySession() if anatomy else None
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
            row=snapshot(result,self.cal,i,'synthetic',cameras,(time.perf_counter()-tick)*1000)
            if self.anatomy:row['constrained'],row['anatomy']=self.anatomy.update(result.observations)
            row['processing_ms']=(time.perf_counter()-tick)*1000
            yield row
            i+=1

class ReplaySource:
    def __init__(self,calibration_path,recording_path,anatomy=False):
        self.cal=Calibration.load(calibration_path)
        self.anatomy=AnatomySession() if anatomy else None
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
            if self.anatomy:row['constrained'],row['anatomy']=self.anatomy.update(e)
            row['processing_ms']=(time.perf_counter()-tick)*1000
            yield row

class Publisher:
    def __init__(self,source,*,period=.1,recorder=None):
        self.source=source; self.period=period; self.recorder=recorder; self.lock=Lock(); self.stop=Event()
        self.payload=b'{"status":"starting"}'; self.thread=Thread(target=self.run,daemon=True)
    def publish(self,row):
        row=dict(row); row['status']='running'; row['published_monotonic_s']=time.monotonic()
        if self.recorder:self.recorder.append(row)
        payload=json.dumps(row,separators=(',',':'),allow_nan=False).encode()
        with self.lock: self.payload=payload
    def run(self):
        last=None; due=time.monotonic(); iterator=iter(self.source)
        try:
            for row in iterator:
                if last is not None:
                    delta=row['capture_s']-last if row['mode'] in ('replay','video','multi_video','rgbd_replay') else 0. if row['mode']=='webcam' else self.period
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
            if self.recorder:self.recorder.stop()
    def read(self):
        with self.lock: return self.payload
    def close(self):
        self.stop.set()
        if self.thread.is_alive(): self.thread.join(3.)
        if self.recorder:self.recorder.stop()

def server_for(publisher,port=0):
    token=secrets.token_urlsafe(32)
    page=Path(__file__).with_name('preview.html').read_bytes().replace(b'__RECORD_TOKEN__',token.encode())
    class Handler(BaseHTTPRequestHandler):
        def host_ok(self):
            return self.headers.get('Host') in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}')
        def do_GET(self):
            if not self.host_ok():
                self.send_error(403); return
            if self.path=='/': payload,kind=page,'text/html; charset=utf-8'
            elif self.path=='/snapshot': payload,kind=publisher.read(),'application/json'
            elif self.path=='/record-status': payload,kind=json.dumps(publisher.recorder.status() if publisher.recorder else {'enabled':False}).encode(),'application/json'
            else: self.send_error(404); return
            self.reply(payload,kind)
        def do_POST(self):
            if not self.host_ok() or self.headers.get('Origin')!='http://'+self.headers.get('Host','') or not secrets.compare_digest(self.headers.get('X-OpticalTrack-Token',''),token):
                self.send_error(403);return
            if self.path=='/head-target':
                mailbox=getattr(publisher.source,'head_target',None)
                if mailbox is None or not publisher.thread.is_alive():self.send_error(409);return
                if self.headers.get('Transfer-Encoding') or self.headers.get('Content-Type')!='application/json':self.send_error(400);return
                try:
                    n=int(self.headers.get('Content-Length','0'))
                    if not 1<=n<=256:raise ValueError('invalid length')
                    self.connection.settimeout(1.)
                    data=json.loads(self.rfile.read(n))
                    if not isinstance(data,dict) or set(data)!={'sequence','x','y'}:raise ValueError('invalid fields')
                    current=json.loads(publisher.read())
                    if current.get('status')!='running' or type(data['sequence']) is not int or not 0<=current['sequence']-data['sequence']<=5:raise ValueError('stale selection')
                    mailbox.put(data['sequence'],data['x'],data['y'])
                except (ValueError,TypeError,KeyError,OSError):self.send_error(400);return
                self.reply(b'{"queued":true}','application/json');return
            if self.headers.get('Content-Length','0')!='0' or self.headers.get('Transfer-Encoding'):
                self.send_error(400);return
            if not publisher.recorder or self.path not in ('/record-start','/record-stop'):
                self.send_error(404);return
            if self.path=='/record-start' and not publisher.thread.is_alive():
                self.send_error(409);return
            try:
                status=publisher.recorder.start() if self.path=='/record-start' else publisher.recorder.stop()
            except OSError:
                self.send_error(500);return
            self.reply(json.dumps(status).encode(),'application/json')
        def reply(self,payload,kind):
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
    p.add_argument('--webcam',action='append',help='explicit /dev/videoN; repeat for independent previews'); p.add_argument('--list-cameras',action='store_true'); p.add_argument('--multi-video'); p.add_argument('--video'); p.add_argument('--model-root',default='.local-models/zoo')
    p.add_argument('--rigid-demo',action='store_true'); p.add_argument('--rgbd-demo',action='store_true'); p.add_argument('--rgbd-replay')
    p.add_argument('--focus',type=int,help='temporary manual focus value for a single webcam'); p.add_argument('--body-hands',action='store_true',help='optional wrist-associated hand landmark tracking'); p.add_argument('--body-regions',action='store_true',help='experimental bounded reuse of pose regions'); p.add_argument('--body-async',action='store_true',help='experimental latest-frame body inference and 2D flow'); p.add_argument('--body-tiles',action='store_true',help='optional overlapping crop inference in body mode'); p.add_argument('--head-neural',choices=('0.2','0.5'),help='optional neural orientation comparison in single webcam head mode'); p.add_argument('--webcam-mode',choices=('verified','face','auto','head','body'),default='verified'); p.add_argument('--video-mode',choices=('verified','async'),default='verified')
    p.add_argument('--video-limit',type=int,default=1800)
    p.add_argument('--record-dir',help='existing local directory, enables opt-in recording controls')
    p.add_argument('--parallel-cameras',action='store_true'); p.add_argument('--max-people',type=int,choices=(1,2,3,4),default=1)
    p.add_argument('--anatomy',action='store_true',help='optional separate calibrated anatomy overlay')
    p.add_argument('--video-rate',type=float,default=1.,help='offline playback rate, 0.1–1; nominal video timestamps unchanged')
    a=p.parse_args()
    if bool(a.calibration)!=bool(a.recording): p.error('replay requires calibration and recording')
    if a.focus is not None and (not a.webcam or len(a.webcam)!=1):p.error('--focus requires one webcam')
    if a.body_regions and a.body_tiles:p.error("choose body regions or body tiles, not both")
    if (a.body_tiles or a.body_async or a.body_regions or a.body_hands) and (not a.webcam or a.webcam_mode!='body'):p.error('body options require body webcam mode')
    if a.head_neural and (not a.webcam or len(a.webcam)!=1 or a.webcam_mode!='head'):p.error('--head-neural requires single webcam head mode')
    if a.list_cameras:
        from camera_inputs import list_devices
        print(json.dumps(list_devices(),indent=2));return
    if sum(bool(v) for v in (a.video,a.recording,a.webcam,a.multi_video,a.rigid_demo,a.rgbd_demo,a.rgbd_replay))>1:p.error('choose one source')
    if a.parallel_cameras and not a.multi_video:p.error('parallel mode requires --multi-video')
    if a.max_people>1 and not (a.multi_video or (a.webcam and a.webcam_mode=='body')):p.error('multi-person requires body webcam mode or --multi-video')
    if a.rigid_demo or a.rgbd_demo or a.rgbd_replay:
        from spatial_preview import RigidDemo,DepthPreview
        source=RigidDemo(a.video_limit) if a.rigid_demo else DepthPreview(a.rgbd_replay,a.video_limit)
    elif a.webcam:
        from camera_inputs import WebcamSource
        if len(set(a.webcam))!=len(a.webcam) or len(a.webcam)>8:p.error('select 1–8 distinct webcams')
        if len(a.webcam)==1:source=WebcamSource(a.webcam[0],model_root=a.model_root,limit=a.video_limit,mode=a.webcam_mode,neural_version=a.head_neural,max_people=a.max_people,body_tiles=a.body_tiles,body_async=a.body_async,focus=a.focus,body_regions=a.body_regions,body_hands=a.body_hands)
        else:
            from live_group import LiveGroup
            source=LiveGroup({d:WebcamSource(d,model_root=a.model_root,limit=a.video_limit,mode=a.webcam_mode,max_people=a.max_people,body_tiles=a.body_tiles,body_async=a.body_async,body_regions=a.body_regions,body_hands=a.body_hands) for d in a.webcam})
    elif a.multi_video:
        from multi_video import MultiVideoSource
        source=MultiVideoSource(a.multi_video,model_root=a.model_root,limit=a.video_limit,anatomy=a.anatomy,parallel=a.parallel_cameras,max_people=a.max_people)
    elif a.video:
        from video_preview import VideoSource
        source=VideoSource(a.video,model_root=a.model_root,mode=a.video_mode,limit=a.video_limit,playback_rate=a.video_rate)
    else: source=ReplaySource(a.calibration,a.recording,anatomy=a.anatomy) if a.recording else SyntheticSource(a.cameras,anatomy=a.anatomy)
    from diagnostic_recording import DiagnosticRecorder
    recorder=DiagnosticRecorder(a.record_dir) if a.record_dir else None
    publisher=Publisher(source,recorder=recorder); server=server_for(publisher,a.port)
    publisher.thread.start()
    print(f'OpticalTrack preview: http://127.0.0.1:{server.server_port} (local only)',flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close(); publisher.close()
if __name__=='__main__': main()
