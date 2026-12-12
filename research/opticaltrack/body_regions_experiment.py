"""Controlled translation of reference photo; aggregate-only benchmark."""
import json,time
from pathlib import Path
import cv2,numpy as np
from zoo_pose import ZooPose
from body_regions import RegionBodyDetector
from body_live import convert

def run():
    cv2.setNumThreads(2)
    im=cv2.imread('.local-models/zoo/pose.jpg')
    if im is None:raise ValueError('reference required')
    im=cv2.cvtColor(cv2.copyMakeBorder(cv2.resize(im,(600,400)),40,40,20,20,cv2.BORDER_CONSTANT),cv2.COLOR_BGR2RGB)
    out={}
    for label,amplitude in [('smooth',12),('large_shift',55)]:
        for mode in ('full','regions'):
            model=ZooPose('.local-models/zoo',max_people=4,robust=True)
            t=[0.]
            detector=RegionBodyDetector(model,clock=lambda:t[0]) if mode=='regions' else model
            ms=[];counts=[];points=[];full=[]
            for i in range(24):
                t[0]=i*.10
                dx=amplitude*np.sin(i/4)
                rgb=cv2.warpAffine(im,np.array([[1,0,dx],[0,1,4*np.sin(i/3)]],float),im.shape[1::-1])
                start=time.perf_counter()
                rows=[d for p in detector.infer(rgb) if (d:=convert(p,rgb.shape[1],rgb.shape[0])) is not None]
                ms.append(1000*(time.perf_counter()-start));counts.append(len(rows))
                points.append(sum(len(r.points) for r in rows))
                if mode=='regions':full.append(detector.diagnostics['region_mode'])
            r={'frames':len(counts),'body_frames':sum(n>0 for n in counts),'mean_points':float(np.mean(points)),
               'median_ms':float(np.median(ms)),'p95_ms':float(np.percentile(ms,95))}
            if mode=='regions':r.update(full_calls=detector.full_calls,reuse_calls=detector.reuse_calls,reuse_accepted=detector.reuse_accepted,fallbacks=full.count('full_fallback'))
            out[label+'_'+mode]=r
    return out
if __name__=='__main__':
    r=run();Path('body-regions-baseline.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
