"""Paired local live preview samples; aggregate metrics only, no image storage."""
import json,time,urllib.request,base64
import cv2,numpy as np
from scipy.spatial.transform import Rotation
from neural_head import NeuralHead
from head_preview import HeadPreview

def run(n=20):
    cv2.setNumThreads(2)
    models={v:NeuralHead(v) for v in ('0.2','0.5')}
    locator=HeadPreview();rows={}
    accepted=0;last=-1
    for i in range(n):
        with urllib.request.urlopen('http://127.0.0.1:8769/snapshot',timeout=2) as r:s=json.load(r)
        if s.get('status')!='running' or s['sequence']==last:time.sleep(.07);continue
        last=s['sequence'];cam=s['cameras'][0]
        im=cv2.imdecode(np.frombuffer(base64.b64decode(cam['jpeg']),np.uint8),cv2.IMREAD_COLOR)
        rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
        result=locator.infer(rgb)
        if not result:continue
        accepted+=1
        for version,m in models.items():
            for scale in (1.,1.4,1.8):
                tick=time.perf_counter();o=m.infer(rgb,result['box'],scale);ms=(time.perf_counter()-tick)*1000
                d=rows.setdefault((version,scale),[]);g=result['orientation']
                if o:
                    r=Rotation.from_matrix(o['R']);p=Rotation.from_matrix(g['R']) if g else None
                    d.append([ms,o['sigma_deg'],np.degrees((r*p.inv()).magnitude()) if p else None])
        time.sleep(.04)
    report={'sample_attempts':n,'face_frames':accepted,'rows':{}}
    for (v,s),a in rows.items():
        err=[r[2] for r in a if r[2] is not None]
        report['rows'][f'{v}_{s}']={'accepted':len(a),'median_ms':float(np.median([r[0] for r in a])),'median_sigma_deg':float(np.median([r[1] for r in a])),'paired':len(err),'median_disagreement_deg':float(np.median(err)) if err else None,'p95_disagreement_deg':float(np.percentile(err,95)) if err else None}
    return report
if __name__=='__main__':print(json.dumps(run(),indent=2))
