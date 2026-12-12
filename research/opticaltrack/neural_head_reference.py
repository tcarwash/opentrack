"""Known image-roll perturbations of one reference photo, not 3D ground truth."""
import json,time
from pathlib import Path
import cv2,numpy as np
from scipy.spatial.transform import Rotation
from neural_head import NeuralHead
from head_preview import HeadPreview,orientation

def run():
    cv2.setNumThreads(2)
    bgr=cv2.imread('.local-models/zoo/pose.jpg')
    if bgr is None:raise ValueError('reference photo required')
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    face=HeadPreview().infer(rgb)
    if not face:raise ValueError('no reference face')
    x,y,w,h=face['box'];center=(x+w/2,y+h/2)
    p=np.array(list(face['points'].values()))
    out={}
    for version in ('0.2','0.5'):
        model=NeuralHead(version)
        for scale in (1.,1.2,1.4,1.6,1.8):
            base=model.infer(rgb,face['box'],scale)
            if not base:continue
            rb=Rotation.from_matrix(base['R']);errors=[];sigmas=[];ms=[];dis=[]
            for angle in (-20,-10,0,10,20):
                a=cv2.getRotationMatrix2D(center,angle,1.)
                im=cv2.warpAffine(rgb,a,rgb.shape[1::-1])
                expected=Rotation.from_euler('z',-angle,degrees=True)*rb
                corners=np.array([[x,y],[x+w,y],[x,y+h],[x+w,y+h]])@a[:,:2].T+a[:,2]
                lo=corners.min(axis=0);hi=corners.max(axis=0)
                box=np.r_[lo,hi-lo]
                t=time.perf_counter();r=model.infer(im,box,scale);ms.append((time.perf_counter()-t)*1000)
                if not r:continue
                q=Rotation.from_matrix(r['R'])
                errors.append(np.degrees((q*expected.inv()).magnitude()));sigmas.append(r['sigma_deg'])
                g=orientation(p@a[:,:2].T+a[:,2],rgb.shape[1],rgb.shape[0])
                if g:dis.append(np.degrees((q*Rotation.from_matrix(g['R']).inv()).magnitude()))
            out[f'{version}_{scale}']={'accepted':len(errors),'frames':5,'median_ms':float(np.median(ms)),'p95_relative_roll_error_deg':float(np.percentile(errors,95)) if errors else None,'median_sigma_deg':float(np.median(sigmas)) if sigmas else None,'median_geometric_disagreement_deg':float(np.median(dis)) if dis else None}
    return out
if __name__=='__main__':
    r=run();Path('neural-head-reference.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
