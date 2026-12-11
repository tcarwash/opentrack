"""Separate local shadow protocol for rigid pose observations.

Requires explicit surveyed model ID and calibration ID. No fusion or VR
driver writes. Receiver rejects synthetic data by default.
"""
import json,math
import numpy as np
from scipy.spatial.transform import Rotation
from external_tracking import HEX,_id,MAX_PACKET,FRAME,CLOCK
from rigid_tracking import RigidEstimate

SCHEMA='opticaltrack.external-rigid'
def validate(d):
    keys={'schema','version','frame','clock','session_id','calibration_id','model_id','object_id','sequence','capture_s','synthetic','position_m','quaternion_xyzw','camera_ids','rms_px','kind'}
    if not isinstance(d,dict) or set(d)!=keys or d['schema']!=SCHEMA or type(d['version']) is not int or d['version']!=1 or d['frame']!=FRAME or d['clock']!=CLOCK or d['kind']!='rigid_marker_pose':raise ValueError('invalid rigid schema')
    if not all(_id(d[k]) for k in ('session_id','object_id')) or not all(isinstance(d[k],str) and HEX.fullmatch(d[k]) for k in ('calibration_id','model_id')):raise ValueError('invalid identifiers')
    if type(d['sequence']) is not int or d['sequence']<0 or type(d['synthetic']) is not bool:raise ValueError('invalid metadata')
    for key,n in [('position_m',3),('quaternion_xyzw',4)]:
        x=d[key]
        if not isinstance(x,list) or len(x)!=n or not all(type(v) in (int,float) and math.isfinite(v) for v in x):raise ValueError('invalid pose')
    if abs(np.linalg.norm(d['quaternion_xyzw'])-1)>1e-6:raise ValueError('invalid quaternion')
    ids=d['camera_ids']
    if not isinstance(ids,list) or not 2<=len(ids)<=32 or not all(_id(i) for i in ids) or len(set(ids))!=len(ids):raise ValueError('two independent cameras required')
    if not all(type(d[k]) in (int,float) and math.isfinite(d[k]) for k in ('capture_s','rms_px')) or not 0<=d['rms_px']<=2:raise ValueError('invalid fit or time')
    return d

def encode(e,*,session_id,calibration_id,model_id,object_id,sequence,clock_origin_s,synthetic):
    r=np.asarray(e.rotation,float)
    if e.kind!='rigid_marker_pose' or r.shape!=(3,3) or not np.allclose(r.T@r,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(r),1.):raise ValueError('invalid rotation')
    d={'schema':SCHEMA,'version':1,'frame':FRAME,'clock':CLOCK,'session_id':session_id,
        'calibration_id':calibration_id,'model_id':model_id,'object_id':object_id,'sequence':sequence,
        'capture_s':clock_origin_s+e.capture_s,'synthetic':synthetic,
        'position_m':np.asarray(e.position_m).tolist(),'quaternion_xyzw':Rotation.from_matrix(r).as_quat().tolist(),
        'camera_ids':list(e.camera_ids),'rms_px':e.rms_px,'kind':e.kind}
    return json.dumps(validate(d),allow_nan=False,separators=(',',':')).encode()

class Receiver:
    def __init__(self,*,session_id,calibration_id,model_id,object_id,max_age_s=.1,allow_synthetic=False):
        if not all(_id(x) for x in (session_id,object_id)) or not all(isinstance(x,str) and HEX.fullmatch(x) for x in (calibration_id,model_id)) or not math.isfinite(max_age_s) or not 0<max_age_s<=1:raise ValueError('invalid receiver configuration')
        self.expected={'session_id':session_id,'calibration_id':calibration_id,'model_id':model_id,'object_id':object_id}
        self.max_age=max_age_s;self.allow_synthetic=allow_synthetic;self.last_sequence=-1;self.last_capture=-math.inf
    def accept(self,packet,now_s):
        if len(packet)>MAX_PACKET or not math.isfinite(now_s):raise ValueError('invalid packet')
        d=validate(json.loads(packet))
        if any(d[k]!=v for k,v in self.expected.items()) or (d['synthetic'] and not self.allow_synthetic):raise ValueError('unexpected source')
        if d['sequence']<=self.last_sequence or d['capture_s']<=self.last_capture or not 0<=now_s-d['capture_s']<=self.max_age:raise ValueError('stale or out-of-order pose')
        self.last_sequence=d['sequence'];self.last_capture=d['capture_s'];return d
