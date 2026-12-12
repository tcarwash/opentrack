"""Single-owner inference worker with a latest-frame mailbox.

The worker never accesses a camera. Result timestamps refer to the submitted
frame, not completion time. Consumers must explicitly align older results
through image history; no stale result is relabeled as current.
"""
from dataclasses import dataclass
from threading import Condition, Thread
import time
import numpy as np
from model_inference import check_rgb

@dataclass(frozen=True)
class Result:
    sequence: int
    capture_s: float
    completed_monotonic_s: float
    value: object
    error: str | None

class LatestInference:
    def __init__(self,detector_factory):
        self._cv=Condition()
        self._pending=None
        self._result=None
        self._closed=False
        self._last_capture=None
        self._sequence=0
        self._submitted=0
        self._replaced=0
        self._completed=0
        self._failure=None
        self._thread=Thread(target=self._run,args=(detector_factory,),daemon=True,name='opticaltrack-inference')
        self._thread.start()

    def submit(self,rgb,capture_s,*,context=None):
        a=check_rgb(rgb)
        if not np.isfinite(capture_s): raise ValueError('invalid capture time')
        with self._cv:
            if self._closed: raise RuntimeError('worker closed')
            if self._failure: raise RuntimeError(self._failure)
            if self._last_capture is not None and capture_s<=self._last_capture:
                raise ValueError('nonmonotonic capture time')
            self._last_capture=capture_s
            self._sequence+=1; self._submitted+=1
            if self._pending is not None: self._replaced+=1
            self._pending=(self._sequence,float(capture_s),a.copy(),context)
            self._cv.notify()
            return self._sequence

    def _run(self,factory):
        try:
            detector=factory()
        except Exception as exc:
            with self._cv:
                self._failure=f'{type(exc).__name__}: {exc}'
                self._pending=None
                self._cv.notify_all()
            return
        try:
            while True:
                with self._cv:
                    self._cv.wait_for(lambda:self._closed or self._pending is not None)
                    if self._closed: break
                    seq,t,a,context=self._pending; self._pending=None
                value=None; error=None
                try: value=detector.infer(a) if context is None else detector.infer(a,context)
                except Exception as exc: error=f'{type(exc).__name__}: {exc}'
                result=Result(seq,t,time.monotonic(),value,error)
                with self._cv:
                    self._completed+=1
                    if not self._closed: self._result=result
                    self._cv.notify_all()
        finally:
            close=getattr(detector,'close',None)
            if callable(close): close()

    def poll(self,*,after_sequence=0,now_capture_s,max_age_s=.15):
        if not np.isfinite([now_capture_s,max_age_s]).all() or max_age_s<=0:
            raise ValueError('invalid freshness limits')
        with self._cv:
            if self._failure: raise RuntimeError(self._failure)
            r=self._result
            if r is None or r.sequence<=after_sequence: return None
            if not 0<=now_capture_s-r.capture_s<=max_age_s+1e-9: return None
            return r

    @property
    def stats(self):
        with self._cv:
            return dict(submitted=self._submitted,replaced=self._replaced,completed=self._completed,
                        pending=int(self._pending is not None))

    def close(self,timeout=5.):
        with self._cv:
            self._closed=True
            self._pending=None
            self._cv.notify_all()
        self._thread.join(timeout)
        if self._thread.is_alive(): raise TimeoutError('inference still running; worker cannot cancel native inference')

    def __enter__(self): return self
    def __exit__(self,*args): self.close()
