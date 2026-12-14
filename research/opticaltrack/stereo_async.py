"""One in-flight inference request in a replaceable subprocess.

No inference backlog and no blocking GUI calls. A hung native model can
be terminated without leaving the cameras or preview stuck.
"""
import multiprocessing as mp
import queue,time
from dataclasses import dataclass

def _worker(request,response,mode,fast,threads,cal,clock):
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    from stereo_preview import Detector
    from stereo_tracking import hands,points
    from stereo_capture import pair_times
    cv2.setNumThreads(threads)
    models=[Detector(mode,fast=fast),Detector(mode,fast=fast)]
    with ThreadPoolExecutor(2) as pool:
        while True:
            pair=request.get()
            if pair is None:break
            start=time.monotonic()
            fs=[pool.submit(m.infer,f) for m,f in zip(models,pair)]
            results=[f.result() for f in fs]
            ts=pair_times(pair,clock);groups=[];face={}
            infer=time.monotonic()-start
            if cal and ts is not None and abs(ts[0]-ts[1])<=.030 and time.monotonic()-min(ts)<=.5:
                groups=hands(results[0][0],results[1][0],cal,ts)
                if results[0][1] and results[1][1]:
                    face=points(results[0][1]['points'],results[1][1]['points'],cal,ts)
                    if len(face)<4:face={}
            response.put((results,groups,face,infer,time.monotonic()-start))

@dataclass
class Result:
    pair:tuple
    detections:object
    groups:object
    face:object
    infer_s:float
    total_s:float

class InferenceWorker:
    def __init__(self,mode,fast,threads,cal,*,clock="arrival",timeout=5.):
        self.args=(mode,fast,threads,cal,clock);self.timeout=timeout
        self.ctx=mp.get_context('spawn');self.restarts=0;self.pending=None;self.started=0.;self.error=None
        self.start()
    def start(self):
        self.closed=False
        self.request=self.ctx.Queue(1);self.response=self.ctx.Queue(1)
        self.proc=self.ctx.Process(target=_worker,args=(self.request,self.response,*self.args),daemon=True)
        self.proc.start()
    def submit(self,pair):
        if self.pending is not None:return False
        try:self.request.put_nowait(pair)
        except queue.Full:return False
        self.pending=pair;self.started=time.monotonic();return True
    def poll(self):
        try:
            r=self.response.get_nowait()
        except queue.Empty:
            r=None
        if r is not None and self.pending is not None:
            out=Result(self.pending,*r);self.pending=None;return out
        if not self.proc.is_alive() or (self.pending is not None and time.monotonic()-self.started>self.timeout):
            self.error='inference worker stopped or timed out'
            self.close()
            self.pending=None
            if self.restarts>=2:raise RuntimeError('inference failed after two restarts')
            self.restarts+=1;self.start()
        return None
    def close(self):
        if self.closed:return
        self.closed=True
        if self.proc.is_alive():
            try:self.request.put_nowait(None)
            except queue.Full:pass
            self.proc.join(.15)
        if self.proc.is_alive():self.proc.terminate();self.proc.join(.5)
        if self.proc.is_alive():self.proc.kill();self.proc.join(.5)
        for q in (self.request,self.response):
            q.cancel_join_thread();q.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
