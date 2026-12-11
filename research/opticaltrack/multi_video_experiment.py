"""Encoded multi-camera integration test with colored targets and fake detector.

Exercises real video decoding, association, calibrated reconstruction, and
timestamp selection; not a neural accuracy or physical camera test.
"""
import json,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import cv2
from calibration import Calibration,CalibratedCamera
from simulate import rig
from biomechanics import articulated_pose
from standalone_demo import palette,render
from multi_video import MultiVideoSource
from zoo_pose import LANDMARKS

def run(codec='FFV1'):
    cv2.setNumThreads(2)
    cal=Calibration([CalibratedCamera(c,640,480) for c in rig(3)])
    names=list(LANDMARKS);colors=palette(names)
    rng=np.random.default_rng(19)
    class Detector:
        def infer(self,rgb):
            p=np.zeros((33,4))
            for n,i in LANDMARKS.items():
                col=np.array(colors[n],int);mask=(np.max(np.abs(rgb.astype(int)-col),axis=2)<(1 if codec=='FFV1' else 35)).astype(np.uint8)
                m=cv2.moments(mask,binaryImage=True)
                if m['m00']>=8:p[i]=[m['m10']/m['m00'],m['m01']/m['m00'],.99,.99]
            return [SimpleNamespace(pixels=p)]
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);cal.save(root/'cal.json');videos={}
        for cid,c in cal.by_id.items():
            path=root/(cid+'.avi')
            w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*codec),30,(640,480))
            if not w.isOpened():raise RuntimeError('video encoder unavailable')
            for i in range(12):
                truth=articulated_pose(i/30)
                if cid=='cam2' and 4<=i<8:truth={n:p+[0,.8,0] for n,p in truth.items()}
                im=render(c,{n:truth[n] for n in names},colors,rng,0.)
                w.write(cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
            w.release();videos[cid]={'path':path.name,'offset_s':0.,'uncertainty_s':.001}
        manifest=root/'manifest.json';manifest.write_text(json.dumps({'calibration':'cal.json','anchor':'cam0','videos':videos,'clock_kind':'independently_synchronized_cfr'}))
        rows=list(MultiVideoSource(manifest,detector_factory=Detector,limit=12))
        errs=[]
        for row in rows:
            truth=articulated_pose(row['capture_s'])
            for n,p in row['observations'].items():
                if n in truth:errs.append(np.linalg.norm(np.array(p['p'])-truth[n])*1000)
        rejected=sum('cam2' in r['association']['rejected'] for r in rows[4:8])
        report={'codec':codec,'frames':len(rows),'metric_observations':len(errs),'p95_error_mm':float(np.percentile(errs,95)),
                'incompatible_cam2_frames_rejected':rejected,'expected_incompatible_frames':4,
                'note':'encoded synthetic colored targets and deterministic color-based detector; not neural tracking accuracy'}
        report['geometry_target_passed']=len(rows)==12 and rejected==4 and report['p95_error_mm']<20
        return report
if __name__=='__main__':
    r={'lossy':run('MJPG'),'lossless':run()};Path('multi-video-baseline.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2));assert r['lossless']['geometry_target_passed']
