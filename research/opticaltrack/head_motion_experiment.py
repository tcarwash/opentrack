"""Synthetic 30 Hz yaw signals with noise and reversal, no camera recording."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from head_motion import HeadMotion

def run():
    result={}
    for name in ('stationary','smooth','reversal'):
        rng=np.random.default_rng(606);t=np.arange(360)/30
        if name=='stationary':truth=np.zeros_like(t)
        elif name=='smooth':truth=25*np.sin(2*np.pi*.45*t)
        else:truth=30*(2/np.pi)*np.arcsin(np.sin(2*np.pi*.8*t))
        raw=truth+rng.normal(0,1.2,len(t));h=HeadMotion();errors={k:[] for k in ('raw','filtered','predicted','adaptive')};future={k:[] for k in errors};absent=0
        for i,(ts,y) in enumerate(zip(t,raw)):
            o=h.update(ts,Rotation.from_euler('y',y,degrees=True).as_matrix())
            if not o:absent+=1;continue
            if i<15:continue
            f=np.interp(ts+.025,t,truth)
            for k in errors:
                v=o[k]['yaw_deg'];errors[k].append(v-truth[i]);future[k].append(v-f)
        result[name]={'samples':len(t),'withheld':absent,'rmse_deg_current':{k:float(np.sqrt(np.mean(np.square(v)))) for k,v in errors.items()},'rmse_deg_25ms_future':{k:float(np.sqrt(np.mean(np.square(v)))) for k,v in future.items()}}
    return result
if __name__=='__main__':
    r=run();Path('head-motion-baseline.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
