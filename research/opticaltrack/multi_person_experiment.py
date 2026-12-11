"""Integration smoke test: concurrent per-camera detection, reordered subjects,
lossless multiview video. Colored targets, not actual people or neural accuracy.
"""
import json,tempfile
from pathlib import Path
from types import SimpleNamespace
import cv2,numpy as np
from calibration import Calibration,CalibratedCamera
from simulate import rig
from biomechanics import articulated_pose
from zoo_pose import LANDMARKS
from multi_video import MultiVideoSource

def run():
    cv2.setNumThreads(2)
    cal=Calibration([CalibratedCamera(c,640,480) for c in rig(3)])
    names=list(LANDMARKS);values=(40,100,160,220)
    palette=[(r,g,b) for r in values for g in values for b in values]
    colors={j:dict(zip(names,palette[j*len(names):(j+1)*len(names)])) for j in range(2)}
    def truth(i):
        return [articulated_pose(i/30),{n:p+[.2,.8,0] for n,p in articulated_pose(.4+i/30).items()}]
    class Detector:
        def infer(self,rgb):
            out=[]
            for j in range(2):
                p=np.zeros((33,4))
                for n,k in LANDMARKS.items():
                    col=np.array(colors[j][n],np.uint8)
                    mask=cv2.inRange(rgb,col,col);m=cv2.moments(mask,binaryImage=True)
                    if m['m00']>=8:p[k]=[m['m10']/m['m00'],m['m01']/m['m00'],.99,.99]
                out.append(SimpleNamespace(pixels=p))
            # Per-camera detector order depends on the top-left image pixel.
            return out[::-1] if rgb[0,0,0] else out
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);cal.save(root/'cal.json');videos={}
        for cid,c in cal.by_id.items():
            path=root/(cid+'.avi')
            w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'FFV1'),30,(640,480))
            if not w.isOpened():raise RuntimeError('FFV1 unavailable')
            for i in range(4):
                image=np.zeros((480,640,3),np.uint8)
                image[0,0]=[255,255,255] if cid=='cam1' else [0,0,0]
                for j,body in enumerate(truth(i)):
                    for n in names:
                        uv,_=c.camera.project(body[n]);x,y=np.rint(uv).astype(int)
                        if 4<=x<636 and 4<=y<476:cv2.circle(image,(x,y),3,colors[j][n],-1)
                w.write(cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
            w.release();videos[cid]={'path':path.name,'offset_s':0.,'uncertainty_s':.001}
        manifest=root/'manifest.json';manifest.write_text(json.dumps({'calibration':'cal.json','anchor':'cam0','videos':videos,'clock_kind':'independently_synchronized_cfr'}))
        rows=list(MultiVideoSource(manifest,detector_factory=Detector,parallel=True,max_people=2,limit=4))
        errors=[]
        for i,row in enumerate(rows):
            assert not row['tracks'],row
            for key,e in row['observations'].items():
                person,n=key.split(':')
                if n in names:errors.append(np.linalg.norm(np.array(e['p'])-truth(i)[int(person[6:])][n])*1000)
        report={'frames':len(rows),'people_per_frame':[r['association']['person_count'] for r in rows],
                'limb_observations':len(errors),'p95_error_mm':float(np.percentile(errors,95)) if errors else None,
                'note':'Synthetic colored targets, lossless videos, deterministic detector; not neural or physical validation.'}
        assert report['people_per_frame']==[2]*4 and report['p95_error_mm']<20,report
        return report
if __name__=='__main__':
    r=run();Path('multi-person-baseline.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
