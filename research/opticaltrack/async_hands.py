"""Independent latest-frame hand worker; exact-frame alignment or delayed inset."""
from collections import deque
from copy import deepcopy
import numpy as np
from hand_live import attach
from verified_pose import checked_flow

class HandWorker:
    def __init__(self,detector):self.detector=detector
    def infer(self,rgb,rows):
        hands=self.detector.detect(rgb,rows)
        return {'hands':hands,'diagnostics':self.detector.diagnostics}

class AsyncHands:
    def __init__(self,worker,*,flow=checked_flow,max_age=.25,preview_age=.50):
        self.worker=worker;self.flow=flow;self.max_age=max_age;self.preview_age=preview_age
        self.history=deque(maxlen=16);self.consumed=0;self.anchor=None;self.raw=[];self.current=[]
        self.last=None;self.diagnostics={};self.expired=0
    def close(self):self.worker.close()
    def propagate(self,hands,frames):
        hands=deepcopy(hands)
        for (_,ta,a),(_,tb,b) in zip(frames,frames[1:]):
            if tb-ta>.12 or a.shape!=b.shape:return []
            out=[]
            for hand in hands:
                names=list(hand['points']);p=np.asarray([hand['points'][k] for k in names],float)
                q,v=self.flow(a,b,p);q=np.asarray(q);v=np.asarray(v,bool).copy()
                if q.shape!=p.shape or v.shape!=(len(p),):raise ValueError('invalid hand flow')
                v &= np.isfinite(q).all(axis=1)&(q[:,0]>=0)&(q[:,0]<b.shape[1])&(q[:,1]>=0)&(q[:,1]<b.shape[0])
                points={k:x.tolist() for k,x,ok in zip(names,q,v) if ok}
                if '0' in points and len(points)>=8:out.append({**hand,'points':points,'kind':'hand_flow'})
            hands=out
        return hands
    def update(self,rgb,t,rows):
        if self.last is not None and t<=self.last:raise ValueError('invalid timestamp')
        if self.history and (t-self.last>.12 or rgb.shape!=self.history[-1][2].shape):
            self.history.clear();self.raw=[];self.current=[];self.anchor=None
        self.last=t
        hints=[{'id':r['id'],'landmarks':deepcopy(r['landmarks'])} for r in rows if r.get('landmarks')]
        seq=self.worker.submit(rgb,t,context=hints);self.history.append((seq,t,rgb.copy()))
        if self.anchor is not None:
            if t-self.anchor>self.preview_age:self.raw=[];self.current=[];self.anchor=None
            elif t-self.anchor>self.max_age:self.current=[]
            elif len(self.history)>1:self.current=self.propagate(self.current,list(self.history)[-2:])
        result=self.worker.poll(after_sequence=self.consumed,now_capture_s=t,max_age_s=10.)
        if result is not None:
            self.consumed=result.sequence;frames=list(self.history)
            i=next((i for i,f in enumerate(frames) if f[0]==result.sequence and f[1]==result.capture_s),None)
            if result.error or i is None or not 0<=t-result.capture_s<=self.preview_age:
                self.expired+=1;self.raw=[];self.current=[];self.anchor=None
                self.diagnostics={'state':'inference_error' if result.error else 'expired'}
            else:
                self.raw=deepcopy(result.value['hands']);self.anchor=result.capture_s
                self.diagnostics={**result.value['diagnostics'],'state':'detected' if self.raw else 'no_hand'}
                self.current=self.propagate(self.raw,frames[i:]) if t-self.anchor<=self.max_age else []
        # Attach only current, checked image points, never the delayed inset.
        current=deepcopy(self.current)
        linked=attach(rows,current)
        for h in current:
            matches=[x for x in linked if x['points']==h['points']]
            if matches:h.update(body_id=matches[0]['body_id'],side=matches[0]['side'])
        age=None if self.anchor is None else t-self.anchor
        return {'current':current,'delayed':deepcopy(self.raw),'age_s':age,
                'diagnostics':{**self.diagnostics,'expired':self.expired,'worker':self.worker.stats,'current':len(current),'attached':len(linked)}}
