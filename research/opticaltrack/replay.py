"""Versioned, local JSONL replay of reconstructed joint observations.

Not a raw image recorder or VR wire protocol. Requires a single known world
frame and a common session-relative clock. No predictions in input records.
"""
import json
import math
from pathlib import Path
import numpy as np
from spatial import JointEstimate

KINDS={'triangulated','depth','rgbd_fused'}
MAX_LINE=1_000_000


def encode_frame(t,estimates):
    t=float(t)
    if not math.isfinite(t) or t<0 or len(estimates)>256:
        raise ValueError('invalid frame')
    joints={}
    for name,e in estimates.items():
        if not isinstance(name,str) or not name or len(name)>100:
            raise ValueError('invalid joint ID')
        if e is None:
            joints[name]=None; continue
        p=np.asarray(e.position_m,dtype=float)
        ids=list(e.camera_ids)
        if (p.shape!=(3,) or not np.isfinite(p).all() or e.kind not in KINDS or
                not math.isfinite(e.capture_s) or abs(e.capture_s-t)>.012000001 or
                not ids or len(ids)>32 or not all(isinstance(i,str) and i and len(i)<=100 for i in ids)
                or len(set(ids))!=len(ids)):
            raise ValueError('invalid observation or timestamp')
        joints[name]={'position_m':p.tolist(),'capture_s':float(e.capture_s),
                      'kind':e.kind,'camera_ids':ids}
    return {'t':t,'joints':joints}


def decode_frame(row):
    if not isinstance(row,dict) or set(row)!={'t','joints'} or not isinstance(row['joints'],dict) or len(row['joints'])>256:
        raise ValueError('invalid frame schema')
    es={}
    for name,e in row['joints'].items():
        if e is None:
            es[name]=None; continue
        if (not isinstance(e,dict) or set(e)!={'position_m','capture_s','kind','camera_ids'} or
                not isinstance(e['camera_ids'],list) or not isinstance(e['kind'],str)):
            raise ValueError('invalid joint schema')
        es[name]=JointEstimate(np.asarray(e['position_m'],dtype=float),float(e['capture_s']),e['kind'],tuple(e['camera_ids']))
    t=float(row['t'])
    encode_frame(t,es)
    return t,es


def write_recording(path,frames,*,calibration_id):
    if not isinstance(calibration_id,str) or not calibration_id or len(calibration_id)>100:
        raise ValueError('calibration ID required')
    # Exclusive creation avoids silently overwriting a recorded session.
    with Path(path).open('x',encoding='utf-8') as f:
        f.write(json.dumps({'schema':'opticaltrack.joint-replay','version':1,
            'frame':'right-handed-metres-y-up','clock':'session-relative-seconds',
            'calibration_id':calibration_id})+'\n')
        last=-1.
        for t,es in frames:
            row=encode_frame(t,es)
            if row['t']<=last: raise ValueError('nonmonotonic recording')
            last=row['t']
            f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')


def read_recording(path,*,calibration_id):
    def read_line(f):
        s=f.readline(MAX_LINE+1)
        if len(s)>MAX_LINE: raise ValueError('oversized record')
        return s
    with Path(path).open(encoding='utf-8') as f:
        header=json.loads(read_line(f))
        if header!={'schema':'opticaltrack.joint-replay','version':1,
            'frame':'right-handed-metres-y-up','clock':'session-relative-seconds',
            'calibration_id':calibration_id} or not calibration_id:
            raise ValueError('incompatible recording')
        last=-1.
        while line:=read_line(f):
            t,es=decode_frame(json.loads(line))
            if t<=last: raise ValueError('nonmonotonic recording')
            last=t
            yield t,es
