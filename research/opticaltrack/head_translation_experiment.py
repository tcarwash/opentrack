"""Known synthetic face projection; compares rotation leakage, not real accuracy."""
import json
from pathlib import Path
import numpy as np,cv2
from scipy.spatial.transform import Rotation
from head_preview import FACE,orientation
from head_translation import pivot_position,relative_position,DEFAULT_PIVOT

def run():
    k=np.array([[640.,0,320],[0,640,240],[0,0,1]])
    out={}
    for name,shape,pivot,noise in [('matched',FACE,DEFAULT_PIVOT,0.),('noise',FACE,DEFAULT_PIVOT,.8),('mismatch',FACE*[1.12,.93,1.3],np.array([0.,12.,85.]),.8)]:
        rng=np.random.default_rng(14);origin=np.array([0.,0.,650.]);errors={n:[] for n in ('face_origin','pivot','eye_scale')};accepted=0
        r0=Rotation.identity();t0=origin-r0.apply(pivot)
        p0=cv2.projectPoints(shape,r0.as_rotvec(),t0,k,None)[0].reshape(5,2)
        o0=orientation(p0,640,480);base=pivot_position(o0);face0=np.array(o0['translation_model']);eye0=np.linalg.norm(p0[1]-p0[0])
        for a in np.linspace(-45,45,91):
            r=Rotation.from_euler('xyz',[.3*a,a,0],degrees=True)
            t=origin-r.apply(pivot)
            p=cv2.projectPoints(shape,r.as_rotvec(),t,k,None)[0].reshape(5,2)+rng.normal(0,noise,(5,2))
            o=orientation(p,640,480)
            if o is None:continue
            accepted+=1
            errors['face_origin'].append(np.linalg.norm(relative_position(o['translation_model'],face0))*100)
            errors['pivot'].append(np.linalg.norm(relative_position(pivot_position(o),base))*100)
            errors['eye_scale'].append(abs(eye0/np.linalg.norm(p[1]-p[0])-1)*100)
        out[name]={'accepted':accepted,'frames':91,'p95_error_percent_neutral_depth':{n:float(np.percentile(v,95)) if v else None for n,v in errors.items()}}
    return out
if __name__=='__main__':
    r=run();Path('head-translation-baseline.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
