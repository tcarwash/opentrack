"""Paired inference on reference photo and two-copy composite; no live capture."""
from pathlib import Path
import json,time
import cv2,numpy as np
from zoo_pose import ZooPose
from body_live import BodyLive,TiledBodyDetector

def run():
    cv2.setNumThreads(2);m=ZooPose('.local-models/zoo',max_people=4)
    im=cv2.imread('.local-models/zoo/pose.jpg')
    a=cv2.resize(im,(500,334))
    out={}
    for name,bgr in [('single',a),('pair',np.concatenate([a,a],axis=1))]:
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        for mode,det in [('full',m),('tiled',TiledBodyDetector(m))]:
            h=BodyLive(det);times=[];counts=[];joints=[]
            for i in range(5):
                t=time.perf_counter();r=h.update(rgb,i/10);times.append((time.perf_counter()-t)*1000)
                counts.append(len(r));joints.append(sum(len(p['landmarks']) for p in r))
            out[name+'_'+mode]={'counts':counts,'joint_counts':joints,'median_ms':float(np.median(times)),'p95_ms':float(np.percentile(times,95))}
    return out
if __name__=='__main__':
    r=run();Path('body-live-baseline.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
