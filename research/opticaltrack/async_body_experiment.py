"""Synthetic image translations with real ZooPose; no physical capture."""
from pathlib import Path
import json,time
import cv2,numpy as np
from zoo_pose import ZooPose
from body_live import BodyLive
from async_body import AsyncBody,BodyWorker
from async_inference import LatestInference

def run():
    cv2.setNumThreads(2)
    im=cv2.imread('.local-models/zoo/pose.jpg')
    if im is None:raise ValueError('missing reference image')
    # Keep the entire reference subject in the frame, with margins for motion.
    im=cv2.resize(im,(600,400)); im=cv2.copyMakeBorder(im,40,40,20,20,cv2.BORDER_CONSTANT)
    im=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
    def make():return BodyLive(ZooPose('.local-models/zoo',max_people=2),max_people=2)
    report={}
    for mode in ('sync','async'):
        h=make() if mode=='sync' else AsyncBody(LatestInference(lambda:BodyWorker(make())))
        try:
            times=[];ages=[];counts=[];lat=[];start=time.monotonic()
            for i in range(90):
                # Nominal 30 Hz arrival; skip no input frames in this controlled experiment.
                due=start+i/30
                time.sleep(max(0,due-time.monotonic()))
                shift=12*np.sin(i/12)
                a=np.array([[1,0,shift],[0,1,3*np.sin(i/9)]],float)
                rgb=cv2.warpAffine(im,a,im.shape[1::-1])
                t=time.monotonic()
                rows=h.update(rgb,t)
                times.append((time.monotonic()-t)*1000)
                lat.append((t-due)*1000);counts.append(len(rows))
                ages.extend(r.get('detector_age_s',0)*1000 for r in rows)
            duration=time.monotonic()-start
            report[mode]={'frames':len(counts),'body_frames':sum(c>0 for c in counts),'median_processing_ms':float(np.median(times)),'p95_processing_ms':float(np.percentile(times,95)),'actual_update_fps':len(counts)/duration,'p95_lateness_ms':float(np.percentile(lat,95)),'median_anchor_age_ms':float(np.median(ages)) if ages else None}
            if mode=='async':report[mode].update(worker=h.worker.stats,accepted=h.accepted,rejected=h.rejected)
        finally:
            if mode=='async':h.close()
    return report
if __name__=='__main__':
    r=run();Path('async-body-baseline.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
