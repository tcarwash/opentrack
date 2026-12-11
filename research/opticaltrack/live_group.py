"""Independent latest-frame webcam previews; deliberately no metric fusion.

Each explicit source has a worker and one replaceable snapshot. Arrival
times are independent per-source; no synchronization is implied.
"""
from threading import Thread,Condition,Event
import time

class LiveGroup:
    def __init__(self,sources,*,max_age_s=.5,period_s=.1):
        self.sources=dict(sources)
        if not 2<=len(self.sources)<=8 or max_age_s<=0 or period_s<=0:
            raise ValueError('invalid camera group')
        self.max_age=max_age_s;self.period=period_s
        self.cv=Condition();self.stop=Event();self.latest={};self.ended=set();self.errors={}
    def _run(self,cid,source):
        iterator=None
        try:
            iterator=iter(source)
            for row in iterator:
                if self.stop.is_set():break
                with self.cv:
                    self.latest[cid]=(time.monotonic(),row);self.cv.notify_all()
        except Exception as e:
            with self.cv:self.errors[cid]=str(e)
        finally:
            if iterator is not None:
                close=getattr(iterator,'close',None)
                if close:close()
            with self.cv:self.ended.add(cid);self.cv.notify_all()
    def __iter__(self):
        threads=[Thread(target=self._run,args=(cid,source),daemon=True,name='ot-live-'+cid) for cid,source in self.sources.items()]
        for t in threads:t.start()
        origin=time.monotonic();sequence=0
        try:
            while not self.stop.is_set():
                with self.cv:
                    self.cv.wait_for(lambda:bool(self.latest) or len(self.ended)==len(self.sources),timeout=.2)
                    now=time.monotonic(); latest=dict(self.latest);errors=dict(self.errors);ended=set(self.ended)
                if not latest and len(ended)==len(self.sources):raise RuntimeError('all camera sources failed: '+str(errors))
                cameras=[];counts=0;timings=[]
                for cid in self.sources:
                    item=latest.get(cid);fresh=item is not None and now-item[0]<=self.max_age
                    if fresh:
                        _,row=item
                        cam=dict(row['cameras'][0]);cam['id']=cid
                        cam['source_state']='ended' if cid in ended else 'active'
                        # A stopped feed never masquerades as a live image.
                        if cid in ended:fresh=False
                    if not fresh:
                        cam={'id':cid,'width':640,'height':480,'jpeg':None,'landmarks':{},
                             'capture_s':None,'uncertainty_s':None,'source_state':'error' if cid in errors else 'ended' if cid in ended else 'waiting/stale'}
                    else:
                        counts+=len(cam['landmarks']);timings.append(row['processing_ms'])
                    cameras.append(cam)
                yield {'mode':'webcam_group','sequence':sequence,'capture_s':now-origin,'calibration_id':None,
                       'calibration_kind':'uncalibrated','camera_count':len(cameras),'matched':None,
                       'cameras':cameras,'observations':{},'tracks':{},'edges':[],
                       'image_track':{'mode':'independent','count':counts,'kind':'mixed'},
                       'processing_ms':max(timings,default=0.),'vr_output':False,
                       'clock_note':'independent host arrival clocks; no synchronization or metric fusion',
                       'source_errors':errors}
                sequence+=1
                if len(ended)==len(self.sources):break
                self.stop.wait(self.period)
        finally:
            self.stop.set()
            for t in threads:t.join(.5)
