"""Bounded independent capture with explicit arrival or driver SOE pairing."""
from collections import deque
from dataclasses import dataclass
from threading import Thread,Condition,Event
import time,math
import cv2
from camera_choice import candidates,select_camera
from camera_focus import FocusLock

def roles(devices=None):
    found=candidates()
    if devices is not None:
        if len(devices)!=2:raise ValueError('choose front and side camera')
        resolved=[select_camera(d) for d in devices]
        if len(set(resolved))!=2 or any(d not in found for d in resolved):
            raise ValueError('choose two different non-headset webcams with stable V4L by-id entries')
        return [(d,found[d]) for d in resolved]
    # Retain the known LifeCam defaults, but require explicit ordering on
    # other rigs instead of silently swapping calibration camera roles.

    out=[]
    for name in ('lifecam_hd-6000','lifecam_hd-5001'):
        matches=[(d,n) for d,n in found.items() if name in n.lower()]
        if len(matches)!=1:raise ValueError('expected one '+name+' camera; specify --devices FRONT SIDE')
        out.append(matches[0])
    return out

@dataclass(frozen=True)
class Frame:
    seq:int
    arrival:float
    image:object
    driver_timestamp:float|None=None
    driver_sequence:int|None=None
    driver_kind:str|None=None
    driver_flags:int|None=None

def pair_times(pair,clock='arrival'):
    if clock=='arrival':return tuple(f.arrival for f in pair)
    if clock!='driver':raise ValueError('unknown pairing clock')
    if any(f.driver_kind!='monotonic-soe' or f.driver_timestamp is None
           or not math.isfinite(f.driver_timestamp)
           or not 0<=f.arrival-f.driver_timestamp<=2 for f in pair):return None
    return tuple(f.driver_timestamp for f in pair)

def pair_skew(pair,clock='arrival'):
    ts=pair_times(pair,clock)
    return abs(ts[0]-ts[1]) if ts is not None else math.inf

class StereoCapture:
    def __init__(self,devices,*,focus=(0,0),size=(640,480),fps=30,backend="opencv"):
        if len(devices)!=2 or devices[0]==devices[1]:raise ValueError('two different cameras required')
        if backend not in ("opencv","native"):raise ValueError("unknown capture backend")
        self.backend=backend
        self.devices=tuple(devices);self.focus=tuple(focus);self.size=size;self.fps=fps
        self.cv=Condition();self.stop=Event();self.queues=[deque(maxlen=12),deque(maxlen=12)]
        self.errors={};self.counts=[0,0];self.used=[0,0];self.threads=[]
    def capture(self,i):
        cap=None;lock=FocusLock(self.devices[i],self.focus[i])
        try:
            if self.backend=="native":
                from native_v4l2 import NativeCamera
                lock.start()
                cap=NativeCamera(self.devices[i],self.size,self.fps)
                while not self.stop.is_set():
                    r=cap.read()
                    if r is None:continue
                    im,stamp,arrival,seq,kind,flags=r
                    with self.cv:
                        self.counts[i]+=1
                        self.queues[i].append(Frame(self.counts[i],arrival,im,stamp,seq,kind,flags))
                        self.cv.notify_all()
                return
            cap=cv2.VideoCapture(self.devices[i],cv2.CAP_V4L2)
            if not cap.isOpened():raise RuntimeError('open failed')
            cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
            for p,v in ((cv2.CAP_PROP_FRAME_WIDTH,self.size[0]),(cv2.CAP_PROP_FRAME_HEIGHT,self.size[1]),(cv2.CAP_PROP_FPS,self.fps),(cv2.CAP_PROP_BUFFERSIZE,1)):cap.set(p,v)
            lock.start()
            while not self.stop.is_set():
                ok,im=cap.read();now=time.monotonic()
                if not ok or im.shape[1::-1]!=self.size:raise RuntimeError('capture or resolution failure')
                with self.cv:
                    self.counts[i]+=1;self.queues[i].append(Frame(self.counts[i],now,im));self.cv.notify_all()
        except Exception as exc:
            with self.cv:self.errors[i]=str(exc);self.cv.notify_all()
        finally:
            try:lock.close()
            finally:
                if cap is not None:cap.release()
    def __enter__(self):
        for i in range(2):
            t=Thread(target=self.capture,args=(i,),name='stereo-camera-'+str(i),daemon=True);t.start();self.threads.append(t)
        return self
    def latest(self):
        with self.cv:return tuple(q[-1] if q else None for q in self.queues)
    def pair(self,max_skew=.030,max_age=.25,timeout=.10,prefer_close=False,fallback_skew=None,clock="arrival"):
        deadline=time.monotonic()+timeout
        with self.cv:
            while not self.stop.is_set():
                if self.errors:raise RuntimeError(str(self.errors))
                now=time.monotonic()
                options=[[f for f in q if f.seq>u and now-f.arrival<=max_age] for q,u in zip(self.queues,self.used)]
                pairs=[(a,b) for a in options[0] for b in options[1] if pair_skew((a,b),clock)<=max_skew]
                if not pairs and fallback_skew is not None:
                    # Wait for a possible close arrival before using a loose
                    # pair for independent 2D inference. Never label this 3D.
                    pairs=[(a,b) for a in options[0] for b in options[1]
                           if now-min(a.arrival,b.arrival)>=max_skew
                           and abs(a.arrival-b.arrival)<=fallback_skew]
                if pairs:
                    # Prefer newest usable pair, then smallest arrival difference.
                    if prefer_close:
                        newest=max(min(a.arrival,b.arrival) for a,b in pairs)
                        # Prefer close arrivals among recent candidates, never
                        # sacrifice more than one nominal frame of freshness.
                        a,b=min((p for p in pairs if min(p[0].arrival,p[1].arrival)>=newest-.034),key=lambda p:(pair_skew(p,clock),abs(p[0].arrival-p[1].arrival),-min(p[0].arrival,p[1].arrival)))
                    else:a,b=max(pairs,key=lambda p:(min(p[0].arrival,p[1].arrival),-abs(p[0].arrival-p[1].arrival)))
                    self.used=[a.seq,b.seq];return a,b
                if now>=deadline:return None
                self.cv.wait(deadline-now)
    def __exit__(self,*_):
        self.stop.set()
        with self.cv:self.cv.notify_all()
        for t in self.threads:t.join(4.)
