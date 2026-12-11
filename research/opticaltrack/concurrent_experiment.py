"""CPU inference concurrency smoke test on the existing local sample image."""
import json,time
from pathlib import Path
import cv2,numpy as np
from zoo_pose import ZooPose
from camera_workers import CameraWorkers

def run():
    cv2.setNumThreads(2)
    im=cv2.resize(cv2.cvtColor(cv2.imread('.local-models/zoo/pose.jpg'),cv2.COLOR_BGR2RGB),(640,426))
    ids=('a','b');frames={i:im for i in ids}
    m=ZooPose('.local-models/zoo');m.infer(im)
    seq=[];par=[];counts=[]
    for _ in range(5):
        t=time.perf_counter();ds={i:m.infer(x) for i,x in frames.items()};seq.append((time.perf_counter()-t)*1000)
        assert all(ds.values())
    with CameraWorkers(ids,lambda:ZooPose('.local-models/zoo')) as w:
        w.infer(frames)
        for _ in range(5):
            t=time.perf_counter();ds=w.infer(frames);par.append((time.perf_counter()-t)*1000);counts.append({i:len(d) for i,d in ds.items()})
            assert all(ds.values())
    # Composite is a detector smoke test, not independently moving subjects.
    composite=np.concatenate([im,im],axis=1)
    people=ZooPose('.local-models/zoo',max_people=4).infer(composite)
    return {'sequential_group_median_ms':float(np.median(seq)),'parallel_group_median_ms':float(np.median(par)),
        'sequential_group_p95_ms':float(np.percentile(seq,95)),'parallel_group_p95_ms':float(np.percentile(par,95)),
        'groups':5,'per_camera_counts':counts,'composite_people_detected':len(people),
        'note':'Two copies of same sample image, CPU only, no decoding or geometry in timed group; composite detector smoke test.'}
if __name__=='__main__':
    r=run();Path('concurrent-baseline.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
