"""Offline reproducible feature correspondence benchmark; no cameras or model downloads.

Supports optional ONNX XFeat under .local-models/research/xfeat.onnx.
Uses the publicly distributed XFeat-ONNX reference image; no user images saved.
It tests *planar image transformations*, not physical 3D pose or stereo depth.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np

def extract_classic(image, name):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    if name=='sift': engine=cv2.SIFT_create(nfeatures=1600)
    elif name=='akaze': engine=cv2.AKAZE_create()
    elif name=='orb': engine=cv2.ORB_create(nfeatures=1600)
    else: raise ValueError(name)
    k,d=engine.detectAndCompute(gray,None)
    if d is None:return np.empty((0,2),np.float32),None
    return np.asarray([p.pt for p in k],np.float32),d

class XFeat:
    def __init__(self, path):
        import onnxruntime as ort
        opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),opt,providers=['CPUExecutionProvider'])
    def extract(self, image):
        inp=np.ascontiguousarray(image[:,:,::-1].transpose(2,0,1)[None].astype(np.float32)/255.)
        p,d,s=self.session.run(None,{'images':inp})
        h,w=image.shape[:2]
        keep=(np.isfinite(p).all(axis=1)&np.isfinite(s)&(s>=.05)&
              (p[:,0]>=3)&(p[:,0]<w-3)&(p[:,1]>=3)&(p[:,1]<h-3))
        order=np.flatnonzero(keep)[np.argsort(-s[keep])[:1600]]
        return p[order],d[order]

def correspond(a,b,norm,ratio):
    p,d=a;q,e=b
    if d is None or e is None or len(d)<2 or len(e)<2:return np.empty((0,2),int)
    bf=cv2.BFMatcher(norm)
    rev={m.queryIdx:m.trainIdx for m in bf.match(e,d)}
    pairs=[(m.queryIdx,m.trainIdx) for group in bf.knnMatch(d,e,k=2)
           if len(group)==2 for m,n in [group]
           if m.distance<ratio*n.distance and rev.get(m.trainIdx)==m.queryIdx]
    return np.asarray(pairs,int).reshape(-1,2)

def transform(image,kind):
    h,w=image.shape[:2]
    H=np.eye(3)
    if kind=='rotation_20':
        H[:2]=cv2.getRotationMatrix2D((w/2,h/2),20,1.0)
    if kind=='scale_065':
        H[:2]=cv2.getRotationMatrix2D((w/2,h/2),0,.65)
    if kind=='perspective':
        src=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
        dst=np.float32([[55,36],[w-75,10],[w-20,h-50],[80,h-35]])
        H=cv2.getPerspectiveTransform(src,dst)
    result=cv2.warpPerspective(image,H,(w,h),borderMode=cv2.BORDER_CONSTANT,borderValue=(112,112,112))
    if kind=='illumination':
        result=np.clip(result.astype(np.float32)*.52+9,0,255).astype(np.uint8)
    if kind=='occluded':
        result[170:370,270:510]=(100,100,100)
    if kind=='blur':
        result=cv2.GaussianBlur(result,(7,7),1.6)
    return result,H

def benchmark(image,methods,rounds=3):
    cv2.setNumThreads(2)
    scenarios=['rotation_20','scale_065','perspective','illumination','occluded','blur']
    output={}
    for method in methods:
        extractor=method[1];results={}
        # Warm model once outside all timing.
        extractor(image)
        for condition in scenarios:
            other,H=transform(image,condition)
            times=[];counts=[];valid=[]
            for _ in range(rounds):
                t=perf_counter();a=extractor(image);b=extractor(other)
                times.append((perf_counter()-t)*500) # ms per image
                m=correspond(a,b,method[2],method[3])
                counts.append(len(m))
                if len(m):
                    pred=cv2.perspectiveTransform(a[0][m[:,0]].astype(np.float32).reshape(-1,1,2),H).reshape(-1,2)
                    errors=np.linalg.norm(pred-b[0][m[:,1]],axis=1)
                    inliers=errors<=4.
                    valid.append((int(inliers.sum()),float(np.median(errors[inliers])) if inliers.any() else None))
                else:valid.append((0,None))
            row={'matches':int(np.median(counts)),'correct_matches_4px':int(np.median([a for a,_ in valid])),
                 'correct_fraction':round(float(np.median([a/max(b,1) for (a,_),b in zip(valid,counts)])),3),
                 'median_extract_ms_per_image':round(float(np.median(times)),2)}
            results[condition]=row
        output[method[0]]=results
    return output

def main():
    p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True,help='public reference image; no image file is written')
    p.add_argument('--xfeat-onnx',type=Path,default=Path('.local-models/research/xfeat.onnx'))
    p.add_argument('--output',type=Path,default=Path('debug/research/feature-comparison.json'))
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--resize',type=int,nargs=2,metavar=('WIDTH','HEIGHT'),help='compare at a different video resolution')
    a=p.parse_args()
    if not 1<=a.rounds<=8:p.error('rounds must be 1–8')
    image=cv2.imread(str(a.reference))
    if image is None:raise ValueError('reference photograph missing')
    if a.resize:
        w,h=a.resize
        if w<192 or h<192 or w>1920 or h>1080:p.error('resolution must be 192..1920 by 192..1080')
        image=cv2.resize(image,(w,h))
    methods=[
        ('sift',lambda im:extract_classic(im,'sift'),cv2.NORM_L2,.75),
        ('akaze',lambda im:extract_classic(im,'akaze'),cv2.NORM_HAMMING,.77),
        ('orb',lambda im:extract_classic(im,'orb'),cv2.NORM_HAMMING,.77)]
    if a.xfeat_onnx.is_file():
        model=XFeat(a.xfeat_onnx)
        methods.append(('xfeat_onnx_third_party',model.extract,cv2.NORM_L2,.80))
    result={'benchmark_kind':'planar_homography_controlled_not_6d', 'reference':str(a.reference),
            'image_shape':list(image.shape),'rounds':a.rounds,'methods':benchmark(image,methods,a.rounds)}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
