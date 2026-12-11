"""Versioned local-only shadow tracking transport, not a VR driver.

Measured triangulated positions only. No orientation or covariance is implied.
Sender and receiver must share a host monotonic clock, session and calibration.
"""
import json
import math
import re
import socket
from dataclasses import dataclass
import numpy as np

MAX_PACKET=32768
SCHEMA='opticaltrack.external-position'
FRAME='right-handed-metres-y-up'
CLOCK='host-monotonic-seconds'
HEX=re.compile(r'^[a-f0-9]{64}$')

def _id(x):
    return isinstance(x,str) and 0<len(x)<=100

def encode(frame,*,session_id,calibration_id,sequence,clock_origin_s,synthetic=False):
    if not _id(session_id) or not isinstance(calibration_id,str) or not HEX.fullmatch(calibration_id):
        raise ValueError('invalid session or calibration')
    if type(sequence) is not int or sequence<0 or not math.isfinite(clock_origin_s):
        raise ValueError('invalid sequence or clock')
    t=clock_origin_s+frame.capture_s
    joints={}
    for name,e in frame.observations.items():
        if e is None or e.kind!='triangulated' or len(e.camera_ids)<2: continue
        p=np.asarray(e.position_m,float)
        if not _id(name) or p.shape!=(3,) or not np.isfinite(p).all() or not math.isfinite(e.capture_s) or abs(e.capture_s-frame.capture_s)>.012000001:
            raise ValueError('invalid observation')
        ids=list(e.camera_ids)
        if len(ids)!=len(set(ids)) or len(ids)>32 or not all(_id(i) for i in ids):
            raise ValueError('invalid source IDs')
        joints[name]={'position_m':p.tolist(),'capture_s':clock_origin_s+e.capture_s,
                      'kind':'triangulated','camera_ids':ids}
    data={'schema':SCHEMA,'version':1,'frame':FRAME,'clock':CLOCK,
        'session_id':session_id,'calibration_id':calibration_id,'sequence':sequence,
        'capture_s':t,'synthetic':bool(synthetic),'joints':joints}
    payload=json.dumps(data,separators=(',',':'),allow_nan=False).encode()
    if len(payload)>MAX_PACKET or len(joints)>256: raise ValueError('oversized packet')
    return payload

@dataclass
class ShadowReceiver:
    session_id: str
    calibration_id: str
    max_age_s: float=.10
    allow_synthetic: bool=False
    last_sequence: int=-1
    last_capture_s: float=-1.
    def __post_init__(self):
        if not _id(self.session_id) or not isinstance(self.calibration_id,str) or not HEX.fullmatch(self.calibration_id) or not math.isfinite(self.max_age_s) or not 0<self.max_age_s<=1:
            raise ValueError('invalid receiver configuration')
    def accept(self,packet,now_s):
        if len(packet)>MAX_PACKET or not math.isfinite(now_s): raise ValueError('invalid packet')
        def reject_constant(s): raise ValueError('nonfinite JSON')
        d=json.loads(packet,parse_constant=reject_constant)
        keys={'schema','version','frame','clock','session_id','calibration_id','sequence','capture_s','synthetic','joints'}
        if not isinstance(d,dict) or set(d)!=keys or d['schema']!=SCHEMA or d['version']!=1 or d['frame']!=FRAME or d['clock']!=CLOCK:
            raise ValueError('incompatible protocol')
        if d['session_id']!=self.session_id or d['calibration_id']!=self.calibration_id:
            raise ValueError('unknown session or calibration')
        if type(d['synthetic']) is not bool or (d['synthetic'] and not self.allow_synthetic):
            raise ValueError('synthetic source rejected')
        seq,t=d['sequence'],d['capture_s']
        if type(seq) is not int or seq<=self.last_sequence or not isinstance(t,(int,float)) or not math.isfinite(t) or t<=self.last_capture_s or not 0<=now_s-t<=self.max_age_s:
            raise ValueError('stale, future or out-of-order packet')
        joints=d['joints']
        if not isinstance(joints,dict) or len(joints)>256: raise ValueError('invalid joints')
        for name,e in joints.items():
            if not _id(name) or not isinstance(e,dict) or set(e)!={'position_m','capture_s','kind','camera_ids'} or e['kind']!='triangulated':
                raise ValueError('invalid observation')
            p=e['position_m']; ts=e['capture_s']; ids=e['camera_ids']
            if (not isinstance(p,list) or len(p)!=3 or not all(type(x) in (int,float) and math.isfinite(x) for x in p)
                or type(ts) not in (int,float) or not math.isfinite(ts) or abs(ts-t)>.012000001
                or not 0<=now_s-ts<=self.max_age_s or not isinstance(ids,list) or not 2<=len(ids)<=32
                or not all(_id(i) for i in ids) or len(ids)!=len(set(ids))):
                raise ValueError('invalid position, time or support')
        self.last_sequence=seq; self.last_capture_s=t
        return d

def send_local(sock,port,payload):
    if sock.family!=socket.AF_INET or sock.type!=socket.SOCK_DGRAM or type(port) is not int or not 1<=port<=65535 or len(payload)>MAX_PACKET:
        raise ValueError('invalid local UDP transport')
    return sock.sendto(payload,('127.0.0.1',port))
