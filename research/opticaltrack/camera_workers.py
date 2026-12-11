"""Bounded concurrent inference for offline camera groups.

Each camera owns one single-thread executor and one model. No model is
shared across cameras. Exactly one outstanding job per camera per group.
"""
from concurrent.futures import ThreadPoolExecutor

class CameraWorkers:
    def __init__(self,camera_ids,factory):
        ids=tuple(camera_ids)
        if not 1<=len(ids)<=8 or len(set(ids))!=len(ids):raise ValueError('invalid camera list')
        self.pools={i:ThreadPoolExecutor(max_workers=1,thread_name_prefix='ot-'+i) for i in ids}
        self.models={};self.closed=False
        try:
            futures={i:p.submit(factory) for i,p in self.pools.items()}
            for i,f in futures.items():self.models[i]=f.result()
        except BaseException:
            self.close();raise
    def infer(self,frames):
        if self.closed or set(frames)!=set(self.pools):raise ValueError('invalid camera group')
        futures={i:self.pools[i].submit(self.models[i].infer,frame) for i,frame in frames.items()}
        # A group is a barrier; no unbounded queue and no stale result substitution.
        return {i:f.result() for i,f in futures.items()}
    def close(self):
        if self.closed:return
        self.closed=True
        for i,p in self.pools.items():
            close=getattr(self.models.get(i),'close',None)
            if callable(close):p.submit(close)
            p.shutdown(wait=True,cancel_futures=False)
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
