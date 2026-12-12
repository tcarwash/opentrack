"""Optional OpenTrack bundled pose-network adapter.

Use the native grayscale patch normalization and xyzw quaternion contract.
The predicted uncertainty is model-reported, not empirically calibrated.
No identity embeddings, metric translation, or independent sensor claim.
"""
from pathlib import Path
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation

def preprocess(rgb,box,scale=1.4):
    import cv2
    x,y,w,h=map(float,box)
    if not np.isfinite([x,y,w,h,scale]).all() or min(w,h)<20 or not 1<=scale<=2.5:return None
    center=(x+w/2,y+h/2)
    size=round(max(w,h)*scale)
    if not 20<=size<=2*max(rgb.shape[:2]) or not (0<=center[0]<rgb.shape[1] and 0<=center[1]<rgb.shape[0]):return None
    g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    patch=cv2.getRectSubPix(g,(size,size),center)
    patch=cv2.resize(patch,(129,129),interpolation=cv2.INTER_AREA)
    # Native histogram quantile: first cumulative count > 90% of pixels.
    q=int(np.searchsorted(np.cumsum(np.bincount(patch.ravel(),minlength=256)),.9*patch.size,side='right'))
    alpha=.45/max(5,q) if q<127 else 1/255
    return (patch.astype(np.float32)*alpha-.5)[None,None],np.array(center),size

def decode(outputs,center,size):
    q=np.asarray(outputs['quat'],float).reshape(4)
    pos=np.asarray(outputs['pos_size'],float).reshape(3)
    box=np.asarray(outputs['box'],float).reshape(4)
    L=np.asarray(outputs['rotaxis_scales_tril'],float).reshape(3,3)
    if not all(np.isfinite(a).all() for a in (q,pos,box,L)) or not .9<=np.linalg.norm(q)<=1.1 or not np.allclose(L,np.tril(L),atol=1e-6) or np.any(np.diag(L)<=0):return None
    if np.any(box[2:]<=box[:2]) or pos[2]<=0 or np.max(np.abs(pos[:2]))>1.2:return None
    r=Rotation.from_quat(q)
    cov=L@L.T
    sigma=float(np.degrees(np.sqrt(np.max(np.linalg.eigvalsh(cov)))))
    if not 0<sigma<90:return None
    return {'R':r.as_matrix().tolist(),'sigma_deg':sigma,'center_px':(center+pos[:2]*size/2).tolist(),
            'size_px':float(pos[2]*size/2),'box_px':np.r_[center+box[:2]*size/2,(box[2:]-box[:2])*size/2].tolist(),
            'kind':'neural_head_orientation','metric':False}

class NeuralHead:
    def __init__(self,version='0.5',root=None,threads=2):
        import onnxruntime as ort
        if version not in ('0.2','0.5') or type(threads) is not int or not 1<=threads<=4:raise ValueError('invalid model settings')
        root=Path(root) if root else Path(__file__).resolve().parents[2]/'tracker-neuralnet/models'
        opts=ort.SessionOptions();opts.intra_op_num_threads=threads;opts.inter_op_num_threads=1
        path=root/f'head-pose-{version}-small.onnx'
        expected={'0.2':'d5b1b7a04ecc2676c70bd932f0a74eb94a54e8b4521e1630eddfb3ada983b1eb','0.5':'7c14f84114fb9eca89759d8a36350c6faae2b4187258cae07afb77a93c2d7eec'}[version]
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=expected:raise ValueError('model digest mismatch')
        self.session=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
        if self.session.get_modelmeta().version!=({'0.2':3,'0.5':4}[version]):raise ValueError('unexpected network version')
        inputs=self.session.get_inputs()
        if len(inputs)!=1 or inputs[0].name!='x' or inputs[0].shape!=[1,1,129,129]:raise ValueError('unexpected network input')
        self.names=['pos_size','quat','box','rotaxis_scales_tril']
        specs={o.name:o.shape for o in self.session.get_outputs()}
        if any(specs.get(k)!=v for k,v in zip(self.names,([1,3],[1,4],[1,4],[1,3,3]))):raise ValueError('unexpected network outputs')
    def infer(self,rgb,box,scale=1.4):
        p=preprocess(rgb,box,scale)
        if p is None:return None
        x,c,s=p
        return decode(dict(zip(self.names,self.session.run(self.names,{'x':x}))),c,s)
