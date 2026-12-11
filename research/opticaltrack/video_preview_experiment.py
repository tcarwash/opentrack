"""Decoded video + real detector integration test; transformed sample photo."""
import json, tempfile
from pathlib import Path
import cv2
import numpy as np
from adaptive_verification_experiment import seq
from video_preview import VideoSource

def run():
    cv2.setNumThreads(2)
    image=cv2.resize(cv2.cvtColor(cv2.imread('.local-models/zoo/pose.jpg'),cv2.COLOR_BGR2RGB),(640,426))
    report={}
    with tempfile.TemporaryDirectory() as d:
        for scenario in ('smooth','stress'):
            path=Path(d)/(scenario+'.avi')
            w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),30,(640,426))
            if not w.isOpened(): raise RuntimeError('video encoding unavailable')
            for a,m in seq(image,scenario,n=60):w.write(cv2.cvtColor(a,cv2.COLOR_RGB2BGR))
            w.release()
            for mode,rate in (('verified',1.),('async',1.),('async',.25)):
                rows=list(VideoSource(path,mode=mode,limit=60,playback_rate=rate))
                counts=[r['image_track']['count'] for r in rows]
                times=[r['processing_ms'] for r in rows]
                report[scenario+'_'+mode+('_quarter' if rate<1 else '')]={'playback_rate':rate,'frames':len(rows),'frames_with_landmarks':sum(n>0 for n in counts),
                    'median_landmarks_all_frames':float(np.median(counts)),
                    'median_processing_ms':float(np.median(times)),'p95_processing_ms':float(np.percentile(times,95)),
                    'metric_observations':sum(len(r['observations']) for r in rows),
                    'reasons':{k:sum(r['image_track']['reason']==k for r in rows) for k in sorted({r['image_track']['reason'] for r in rows})}}
    return report
if __name__=='__main__':
    r=run();Path('video-preview-baseline.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
