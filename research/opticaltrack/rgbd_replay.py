"""Local registered RGB-D interchange, with explicit calibration and units.

The archive contains rectified RGB, optical-axis depth in millimetres, a
validity mask and paired mapped timestamps. Native Kinect frames must first
be registered by a device-specific backend; no raw disparity interpretation.
"""
from pathlib import Path
import json
import numpy as np
from calibration import Calibration
from rgbd_capture import registered_mm

def write_frame(path,frame):
    path=Path(path)
    # Quantization is explicit; invalid depths stored as zero.
    values=np.zeros(frame.depth_m.shape,dtype=np.uint16)
    d=np.rint(frame.depth_m[frame.valid]*1000)
    if np.any((d<1)|(d>65535)):raise ValueError('depth outside uint16 millimetres')
    values[frame.valid]=d.astype(np.uint16)
    with path.open('xb') as f:
        np.savez_compressed(f,rgb=frame.rgb,depth_mm=values,valid=frame.valid,
            rgb_time_s=frame.rgb_time_s,depth_time_s=frame.depth_time_s,
            calibration_id=frame.calibration_id,camera_id=frame.camera.camera.camera_id,
            depth_sigma_m=frame.depth_sigma_m)

class RGBDReplay:
    def __init__(self,manifest):
        path=Path(manifest).resolve(strict=True)
        d=json.loads(path.read_text())
        if set(d)!={'schema','version','calibration','frames','depth_kind'} or d['schema']!='opticaltrack.rgbd-replay' or d['version']!=1 or d['depth_kind']!='registered_optical_z_mm':
            raise ValueError('incompatible RGB-D manifest')
        self.root=path.parent;self.cal=Calibration.load(self.root/d['calibration'])
        if not isinstance(d['frames'],list) or not 1<=len(d['frames'])<=18000:raise ValueError('invalid frame count')
        self.paths=[(self.root/p).resolve(strict=True) for p in d['frames']]
        if not all(p.is_file() and p.suffix=='.npz' for p in self.paths):raise ValueError('expected local NPZ frames')
    def __iter__(self):
        last={}
        for path in self.paths:
            # Local trusted archives only; never enable pickle.
            with np.load(path,allow_pickle=False) as a:
                if set(a.files)!={'rgb','depth_mm','valid','rgb_time_s','depth_time_s','calibration_id','camera_id','depth_sigma_m'}:raise ValueError('invalid frame keys')
                cid=str(a['camera_id'].item());calid=str(a['calibration_id'].item())
                if calid!=self.cal.id or cid not in self.cal.by_id:raise ValueError('calibration mismatch')
                t=float(a['rgb_time_s'].item());dt=float(a['depth_time_s'].item())
                if cid in last and (t<=last[cid][0] or dt<=last[cid][1]):raise ValueError('nonmonotonic RGB-D time')
                if a['depth_mm'].dtype!=np.uint16 or a['valid'].dtype!=np.bool_:raise ValueError('explicit depth units and mask required')
                frame=registered_mm(self.cal.by_id[cid],a['rgb'],a['depth_mm'],a['valid'],t,dt,calid,depth_sigma_m=float(a['depth_sigma_m'].item()))
                last[cid]=(t,dt)
                yield frame
