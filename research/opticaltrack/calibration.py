"""Versioned calibrated camera rigs; synthetic or independently calibrated.

The camera model uses undistorted image coordinates. Stored extrinsics map
right-handed Y-up world metres into OpenCV camera coordinates.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
from spatial import Camera


@dataclass(frozen=True)
class CalibratedCamera:
    camera: Camera
    width: int
    height: int
    distortion: tuple = (0.,0.,0.,0.,0.)
    def __post_init__(self):
        if (type(self.width) is not int or type(self.height) is not int or
            not 1<=self.width<=8192 or not 1<=self.height<=8192 or
            len(self.distortion) not in (4,5,8) or not np.isfinite(self.distortion).all()):
            raise ValueError('invalid image calibration')
        object.__setattr__(self,'distortion',tuple(float(x) for x in self.distortion))

    def undistort(self,points):
        a=np.asarray(points,float)
        if a.ndim!=2 or a.shape[1]!=2 or not np.isfinite(a).all():
            raise ValueError('invalid pixels')
        if not len(a) or not any(self.distortion): return a.copy()
        import cv2
        return cv2.undistortPoints(a.reshape(-1,1,2),self.camera.K,np.array(self.distortion),
                                   P=self.camera.K).reshape(-1,2)


class Calibration:
    def __init__(self,cameras):
        self.cameras=tuple(cameras)
        ids=[c.camera.camera_id for c in self.cameras]
        if not 1<=len(ids)<=32 or len(set(ids))!=len(ids) or not all(isinstance(i,str) and 0<len(i)<=100 for i in ids):
            raise ValueError('invalid camera IDs')
        self.by_id={c.camera.camera_id:c for c in self.cameras}
    def as_dict(self):
        return {'schema':'opticaltrack.calibration','version':1,'frame':'right-handed-metres-y-up',
          'cameras':[{'id':c.camera.camera_id,'width':c.width,'height':c.height,
                      'K':c.camera.K.tolist(),'R':c.camera.R.tolist(),'t':c.camera.t.tolist(),
                      'distortion':list(c.distortion)} for c in sorted(self.cameras,key=lambda c:c.camera.camera_id)]}
    @property
    def id(self):
        return hashlib.sha256(json.dumps(self.as_dict(),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    def save(self,path):
        with Path(path).open('x') as f: json.dump(self.as_dict(),f,indent=2,allow_nan=False)
    @classmethod
    def load(cls,path):
        with Path(path).open() as f:
            data=json.loads(f.read(1000001))
        if (not isinstance(data,dict) or set(data)!={'schema','version','frame','cameras'} or
            data['schema']!='opticaltrack.calibration' or data['version']!=1 or
            data['frame']!='right-handed-metres-y-up' or not isinstance(data['cameras'],list)):
            raise ValueError('invalid calibration schema')
        cams=[]
        for c in data['cameras']:
            if not isinstance(c,dict) or set(c)!={'id','width','height','K','R','t','distortion'}:
                raise ValueError('invalid camera schema')
            cams.append(CalibratedCamera(Camera(c['id'],c['K'],c['R'],c['t']),c['width'],c['height'],tuple(c['distortion'])))
        return cls(cams)
