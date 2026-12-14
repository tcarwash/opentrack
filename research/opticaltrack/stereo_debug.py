"""Explicit, bounded local recording of decoded camera frames for calibration debugging."""
import json,time,os
from pathlib import Path
import cv2
import numpy as np

class DebugRecorder:
    def __init__(self,root,seconds=15,*,interval=.25,metadata=None):
        if not 1<=seconds<=60 or interval<.2:raise ValueError('invalid debug recording limits')
        self.path=Path(root)/time.strftime('stereo-%Y%m%d-%H%M%S')
        self.path.mkdir(parents=True,exist_ok=False,mode=0o700)
        self.seconds=seconds;self.interval=interval;self.started=time.monotonic();self.next=self.started
        self.limit=240;self.byte_limit=128*1024*1024;self.bytes=0;self.count=0;self.closed=False
        self.meta=dict(metadata or {})
        self.file=(self.path/'pairs.jsonl').open('x')
        self.save_meta('recording')
    def save_meta(self,status):
        d={**self.meta,'version':1,'status':status,'pairs':self.count,'bytes':self.bytes,'duration_limit_s':self.seconds,'interval_s':self.interval,'timestamps':'host monotonic arrivals, not exposure','format':'lossless PNG of decoded webcam frames; no audio'}
        p=self.path/'recording.json'
        tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
    def tick(self,now=None):
        now=time.monotonic() if now is None else now
        if not self.closed and (now-self.started>=self.seconds or self.count>=self.limit):self.close('complete')
    def add(self,pair,rows,now=None):
        now=time.monotonic() if now is None else now
        self.tick(now)
        if self.closed or now<self.next:return
        encoded=[]
        for frame in pair:
            ok,buf=cv2.imencode('.png',frame.image,[cv2.IMWRITE_PNG_COMPRESSION,1])
            if not ok:raise RuntimeError('debug PNG encode failed')
            encoded.append(buf.tobytes())
        size=sum(map(len,encoded))
        if self.bytes+size>self.byte_limit:self.close('size limit');return
        files=[]
        for role,data in zip(('front','side'),encoded):
            p=self.path/f'{self.count:04d}-{role}.png';p.write_bytes(data);files.append(p.name)
        row={'index':self.count,'files':files,'sequences':[f.seq for f in pair],'arrival_s':[f.arrival-self.started for f in pair],'arrival_skew_ms':1000*abs(pair[0].arrival-pair[1].arrival),
             'markers':[r[2] for r in rows],'corners':[{str(k):np.asarray(v).tolist() for k,v in r[1].items()} for r in rows],'orientation':[r[3] for r in rows]}
        self.file.write(json.dumps(row,allow_nan=False)+'\n');self.file.flush()
        self.count+=1;self.bytes+=size;self.next=now+self.interval
    def close(self,status='stopped'):
        if self.closed:return
        self.closed=True;self.file.close();self.save_meta(status)
        print('Debug recording:',self.path,'pairs:',self.count,flush=True)
    def status(self):
        return ('REC '+str(self.count)+' pairs '+f'{max(0,self.seconds-(time.monotonic()-self.started)):.0f}s left') if not self.closed else f'Recording saved: {self.count} pairs'
