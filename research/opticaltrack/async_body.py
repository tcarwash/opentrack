"""Latest-frame multi-body preview with bounded, checked 2D propagation.
Delayed 3D is a separately labeled anchor snapshot, not current 3D tracking.
"""
from collections import deque
from copy import deepcopy
import time
import numpy as np
from async_inference import LatestInference
from body_continuity import TORSO
from verified_pose import checked_flow

class BodyWorker:
    def __init__(self,body):self.body=body
    def infer(self,rgb):
        # Association inside this worker uses processing-start monotonic time.
        rows=self.body.update(rgb,time.monotonic())
        return {"rows":rows,"detector":self.body.detector_diagnostics}

class AsyncBody:
    def __init__(self,worker,*,max_age=.22,max_gap=.10,flow=checked_flow):
        self.worker=worker;self.max_age=max_age;self.max_gap=max_gap;self.flow=flow
        self.history=deque(maxlen=10);self.last=None;self.consumed=0;self.anchor=None;self.rows=[]
        self.accepted=0;self.rejected=0
        self.anchor_rows=[];self.preview_age=.35;self.state="waiting_for_inference"
        self.nonempty=0;self.empty=0;self.errors=0;self.last_result_age_ms=None;self.detector_diagnostics={}
        self.recovery_attempts=None;self.recovery_accepted=None
    def close(self):self.worker.close()
    def propagate(self,rows,frames):
        rows=deepcopy(rows)
        for (_,ta,a),(_,tb,b) in zip(frames,frames[1:]):
            if tb-ta>self.max_gap or a.shape!=b.shape:return []
            out=[]
            for row in rows:
                names=[k for k in row['landmarks'] if k not in ('shoulder_midpoint','hip_midpoint')]
                if not names:continue
                p=np.asarray([row['landmarks'][k] for k in names],float)
                q,v=self.flow(a,b,p);q=np.asarray(q);v=np.asarray(v,bool).copy()
                if q.shape!=p.shape or v.shape!=(len(p),):raise ValueError('invalid flow result')
                v &= np.isfinite(q).all(axis=1)&(q[:,0]>=0)&(q[:,0]<b.shape[1])&(q[:,1]>=0)&(q[:,1]<b.shape[0])
                points={k:x.tolist() for k,x,ok in zip(names,q,v) if ok}
                if len(points)<3 or len(set(TORSO)&points.keys())<2:continue
                # Individually checked joints remain usable even if unrelated limbs fail.
                # Midpoints are derived again, never independently propagated.
                for name,a1,b1 in [('shoulder_midpoint','left_shoulder','right_shoulder'),('hip_midpoint','left_hip','right_hip')]:
                    if a1 in points and b1 in points:points[name]=((np.asarray(points[a1])+points[b1])/2).tolist()
                row['flow_fraction']=len(points)/max(1,row['anchor_count'])
                xy=np.asarray(list(points.values()))
                row['landmarks']=points;row['box']=np.r_[xy.min(axis=0),xy.max(axis=0)].tolist()
                hands=[]
                for hand in row.get('hands',[]):
                    wrist=points.get(hand['side']+'_wrist')
                    if wrist is None:continue
                    names=list(hand['points'])
                    p=np.asarray([hand['points'][k] for k in names],float)
                    q,v=self.flow(a,b,p);q=np.asarray(q);v=np.asarray(v,bool).copy()
                    if q.shape!=p.shape or v.shape!=(len(p),):raise ValueError('invalid hand flow result')
                    v &= np.isfinite(q).all(axis=1)&(q[:,0]>=0)&(q[:,0]<b.shape[1])&(q[:,1]>=0)&(q[:,1]<b.shape[0])
                    hp={k:x.tolist() for k,x,ok in zip(names,q,v) if ok}
                    if '0' not in hp or len(hp)<8:continue
                    if np.linalg.norm(np.asarray(hp['0'])-wrist)>35:continue
                    hands.append({**hand,'points':hp,'kind':'hand_flow'})
                if 'hands' in row:row['hands']=hands
                row['kind']='flow';out.append(row)
            rows=out
        return rows
    def update(self,rgb,t):
        if not np.isfinite(t) or (self.last is not None and t<=self.last):raise ValueError('invalid time')
        if self.history and (t-self.last>self.max_gap or rgb.shape!=self.history[-1][2].shape):
            self.history.clear();self.rows=[];self.anchor=None;self.anchor_rows=[];self.state="capture_gap"
        self.last=t
        seq=self.worker.submit(rgb,t);self.history.append((seq,t,rgb.copy()))
        if self.anchor is not None:
            if t-self.anchor>self.preview_age:self.rows=[];self.anchor=None;self.anchor_rows=[]
            elif t-self.anchor>self.max_age:self.rows=[]
            elif len(self.history)>1:self.rows=self.propagate(self.rows,list(self.history)[-2:])
        result=self.worker.poll(after_sequence=self.consumed,now_capture_s=t,max_age_s=10.)
        if result is not None:
            self.consumed=result.sequence
            frames=list(self.history)
            idx=next((i for i,f in enumerate(frames) if f[0]==result.sequence and f[1]==result.capture_s),None)
            self.last_result_age_ms=1000*(t-result.capture_s)
            if result.error:
                self.errors+=1;self.rejected+=1;self.state="inference_error"
                self.rows=[];self.anchor_rows=[];self.anchor=None
            elif idx is None or not 0<=t-result.capture_s<=self.preview_age:
                self.rejected+=1;self.state="result_expired"
            else:
                # Fresh empty detection invalidates old track; do not silently keep it.
                value=result.value
                if isinstance(value,dict):
                    self.detector_diagnostics=dict(value.get("detector",{}));value=value.get("rows",[])
                rows=deepcopy(value or [])
                for row in rows:
                    row['anchor_count']=len(row['landmarks'])
                    row['relative_body_delayed']=row.pop('relative_body',{})
                self.anchor_rows=deepcopy(rows)
                self.rows=self.propagate(rows,frames[idx:]) if t-result.capture_s<=self.max_age else []
                self.anchor=result.capture_s
                self.accepted+=1
                if rows:self.nonempty+=1;self.state="neural_detection"
                else:
                    self.empty+=1;self.state="body_pending_or_ambiguous" if self.detector_diagnostics.get("unconfirmed_or_ambiguous") else "neural_no_body"
        out=deepcopy(self.rows)
        for row in out:
            row['detector_age_s']=t-self.anchor
            if row['detector_age_s']>1e-9:
                row['kind']='flow'
                row['relative_body']={}
            else:row['relative_body']=row['relative_body_delayed']
        if self.anchor is not None and t-self.anchor<=self.preview_age:
            visible={r['id'] for r in out}
            for row in self.anchor_rows:
                if row['id'] not in visible and row['relative_body_delayed']:
                    delayed=deepcopy(row)
                    delayed.update(kind='delayed_detection',landmarks={},relative_body={},box=None,hands=[],detector_age_s=t-self.anchor)
                    out.append(delayed)
        return out

    @property
    def diagnostics(self):
        return {'last_result':self.state,'nonempty_results':self.nonempty,'empty_results':self.empty,
                'rejected_results':self.rejected,'inference_errors':self.errors,'last_result_age_ms':self.last_result_age_ms,'detector':self.detector_diagnostics}
