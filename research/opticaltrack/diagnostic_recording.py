"""Opt-in local diagnostic JSONL recording, with bounded sessions.

No raw images by default, no arbitrary client paths, no metric replay format
claim. Preserve source mode and raw/inferred/constraint distinctions.
"""
import json,threading,time,uuid
from pathlib import Path

class DiagnosticRecorder:
    def __init__(self,directory,*,max_frames=18000,max_bytes=128*1024*1024):
        self.root=Path(directory).resolve(strict=True)
        if not self.root.is_dir():raise ValueError('record directory must exist')
        if type(max_frames) is not int or not 1<=max_frames<=18000 or type(max_bytes) is not int or max_bytes<1024:
            raise ValueError('invalid recording limits')
        self.max_frames=max_frames;self.max_bytes=max_bytes;self.lock=threading.Lock()
        self.file=None;self.name=None;self.frames=0;self.bytes=0;self.state='idle'
    def _status(self):
        return {'enabled':True,'state':self.state,'file':self.name,'frames':self.frames,'bytes':self.bytes}
    def status(self):
        with self.lock:return self._status()
    def start(self):
        with self.lock:
            if self.file:return self._status()
            self.name='opticaltrack-'+uuid.uuid4().hex+'.jsonl'
            self.file=(self.root/self.name).open('xb')
            header=json.dumps({'schema':'opticaltrack.diagnostic','version':1,'raw_images':False},separators=(',',':')).encode()+b'\n'
            self.file.write(header);self.frames=0;self.bytes=len(header);self.state='recording'
            return self._status()
    def _stop(self,state):
        if self.file:self.file.close();self.file=None
        self.state=state
    def stop(self):
        with self.lock:
            if self.file:self._stop('stopped')
            return self._status()
    def append(self,row):
        with self.lock:
            if not self.file:return
            clean={k:v for k,v in row.items() if k!='cameras'}
            clean['cameras']=[{k:v for k,v in c.items() if k!='jpeg'} for c in row.get('cameras',[])]
            payload=json.dumps(clean,separators=(',',':'),allow_nan=False).encode()+b'\n'
            if self.frames>=self.max_frames or self.bytes+len(payload)>self.max_bytes:
                self._stop('limit reached');return
            try:
                self.file.write(payload);self.file.flush()
                self.frames+=1;self.bytes+=len(payload)
            except OSError:
                self._stop('write error')
