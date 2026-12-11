"""Calibrated single-subject multi-video replay, with explicit clock metadata.

Inputs must be pre-synchronized CFR recordings with independently established
clock offsets and uncertainty. No assumption of synchronization by filename.
"""
from pathlib import Path
import json,base64,time
import numpy as np
from calibration import Calibration
from pipeline import Pipeline,zoo_landmarks
from zoo_pose import ZooPose
from association import select_views
from preview import snapshot
from video_preview import IMAGE_EDGES
from anatomy_session import AnatomySession
from camera_workers import CameraWorkers
from multi_person import reconstruct_people

class MultiVideoSource:
    def __init__(self,manifest,*,model_root='.local-models/zoo',limit=1800,detector_factory=None,anatomy=False,parallel=False,max_people=1):
        path=Path(manifest).resolve(strict=True);self.root=path.parent
        d=json.loads(path.read_text())
        if set(d)!={'calibration','anchor','videos','clock_kind'} or d['clock_kind']!='independently_synchronized_cfr':
            raise ValueError('explicit synchronized CFR manifest required')
        self.cal=Calibration.load(self.root/d['calibration']);self.anchor=d['anchor'];self.videos=d['videos']
        if set(self.videos)!=set(self.cal.by_id) or self.anchor not in self.videos or not 2<=len(self.videos)<=8:
            raise ValueError('manifest/calibration camera mismatch')
        self.limit=limit
        if type(limit) is not int or not 1<=limit<=18000:raise ValueError('invalid limit')
        for cid,v in self.videos.items():
            if set(v)!={'path','offset_s','uncertainty_s'} or not np.isfinite([v['offset_s'],v['uncertainty_s']]).all() or not 0<=v['uncertainty_s']<=.012:
                raise ValueError('invalid video timing metadata')
            if not (self.root/v['path']).resolve(strict=True).is_file():raise ValueError('local video file required')
        if type(max_people) is not int or not 1<=max_people<=4 or (anatomy and max_people>1):raise ValueError("multi-person anatomy not supported")
        self.max_people=max_people;self.parallel=parallel
        self.factory=detector_factory or (lambda:ZooPose(model_root,max_people=max_people))
        self.anatomy=AnatomySession() if anatomy else None
    def __iter__(self):
        import cv2
        cv2.setNumThreads(2)
        caps={};fps={};workers=None;model=None;pipe=Pipeline(self.cal,self.anchor)
        try:
            for cid,v in self.videos.items():
                cap=cv2.VideoCapture(str((self.root/v['path']).resolve()));caps[cid]=cap
                fps[cid]=float(cap.get(cv2.CAP_PROP_FPS))
                if not cap.isOpened() or not 10<=fps[cid]<=60:raise ValueError('unsupported video')
            if max(fps.values())-min(fps.values())>1e-4:raise ValueError('CFR videos must have same frame rate')
            rate=fps[self.anchor]
            if self.parallel:workers=CameraWorkers(caps,self.factory)
            else:model=self.factory()
            # Negative timestamps are prohibited by metric replay schema.
            shift=-min(0.,min(v['offset_s'] for v in self.videos.values()))
            for i in range(self.limit):
                tick=time.perf_counter();views={};cams=[];times={};images={}
                for cid,cap in caps.items():
                    ok,bgr=cap.read()
                    if not ok:
                        if i==0:raise ValueError('empty recording')
                        return
                    c=self.cal.by_id[cid]
                    if bgr.shape[:2]!=(c.height,c.width):raise ValueError('native calibrated resolution required')
                    ts=i/rate+self.videos[cid]['offset_s']+shift;times[cid]=ts
                    images[cid]=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                    ok,jpeg=cv2.imencode('.jpg',bgr,[cv2.IMWRITE_JPEG_QUALITY,72])
                    if not ok:raise RuntimeError('JPEG failure')
                    cams.append({'id':cid,'capture_s':ts,'uncertainty_s':self.videos[cid]['uncertainty_s'],
                      'width':c.width,'height':c.height,'jpeg':base64.b64encode(jpeg).decode(),
                      'landmarks':{},
                      'landmark_kind':'detector','image_edges':IMAGE_EDGES})
                detections=workers.infer(images) if workers else {cid:model.infer(im) for cid,im in images.items()}
                people={cid:[zoo_landmarks(p) for p in ds[:self.max_people]] for cid,ds in detections.items()}
                for cam in cams:
                    cid=cam['id']
                    cam['person_count']=len(people[cid])
                    cam['landmarks']={n:list(p.pixel) for person in people[cid][:1] for n,p in person.items()} if self.max_people==1 else {f'{j}:{n}':list(p.pixel) for j,person in enumerate(people[cid]) for n,p in person.items()}
                    if self.max_people>1:cam['image_edges']=[(f'{j}:{a}',f'{j}:{b}') for j in range(len(people[cid])) for a,b in IMAGE_EDGES]
                if self.max_people>1:
                    from pipeline import PipelineFrame
                    groups=reconstruct_people(self.cal,people,self.anchor,times,{cid:v['uncertainty_s'] for cid,v in self.videos.items()})
                    estimates={f'person{j}:{n}':e for j,_,es in groups for n,e in es.items()}
                    matched=tuple(sorted({cid for _,ids,_ in groups for cid in ids}))
                    row=snapshot(PipelineFrame(times[self.anchor],matched,estimates,{}),self.cal,i,'multi_video',cams,(time.perf_counter()-tick)*1000)
                    row['edges']=[(f'person{j}:{a}',f'person{j}:{b}') for j,_,_ in groups for a,b in IMAGE_EDGES]
                    row['association']={'person_count':len(groups),'method':'frame-local reciprocal unique matches; not persistent identities'}
                    row['clock_note']='declared synchronized video; frame-local people, raw layer only'
                    yield row
                    continue
                views={cid:ps[0] if len(ps)==1 else {} for cid,ps in people.items()}
                # Reject mismatched time groups before checking spatial compatibility.
                av=self.videos[self.anchor];at=times[self.anchor]
                eligible={cid:p for cid,p in views.items() if cid==self.anchor or
                    abs(times[cid]-at)+av['uncertainty_s']+self.videos[cid]['uncertainty_s']<=.012}
                selected=select_views(self.cal,eligible,self.anchor)
                # Each group is evaluated independently; do not allow a
                # previously rejected secondary frame to leak into a later group.
                for q in pipe.matcher.queues.values():q.clear()
                for cid in caps:
                    if cid!=self.anchor and cid not in selected:continue
                    pipe.push(cid,i,times[cid],selected.get(cid,{}),uncertainty_s=self.videos[cid]['uncertainty_s'],timestamp_kind='declared_video_exposure')
                f=pipe.step()
                row=snapshot(f,self.cal,i,'multi_video',cams,(time.perf_counter()-tick)*1000)
                row['clock_note']='declared synchronized CFR recording; not live exposure validation'
                row['association']={'accepted':list(selected),'rejected':sorted(set(views)-set(selected)),
                    'method':'single-subject geometric compatibility; not identity proof'}
                row['edges']=IMAGE_EDGES
                if self.anatomy:row['constrained'],row['anatomy']=self.anatomy.update(f.observations)
                row['processing_ms']=(time.perf_counter()-tick)*1000
                yield row
        finally:
            if workers:workers.close()
            for cap in caps.values():cap.release()
