"""Explicit offline local model adapters; never open a camera or download weights."""
from pathlib import Path
import numpy as np

def check_rgb(rgb):
    a=np.asarray(rgb)
    if a.ndim!=3 or a.shape[2]!=3 or a.dtype!=np.uint8 or min(a.shape[:2])<2:
        raise ValueError('expected RGB uint8 image')
    return np.ascontiguousarray(a)

class PoseLite:
    """MediaPipe 33 landmark estimates; image coordinates, not measured 3D."""
    def __init__(self,weights):
        import mediapipe as mp
        self.mp=mp
        opts=mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(weights)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,num_poses=1)
        self.model=mp.tasks.vision.PoseLandmarker.create_from_options(opts)
    def infer(self,rgb):
        a=check_rgb(rgb)
        result=self.model.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=a))
        return [np.array([[l.x*a.shape[1],l.y*a.shape[0],l.visibility,l.presence]
                          for l in pose]) for pose in result.pose_landmarks]
    def close(self):
        self.model.close()

class RelativeDepthONNX:
    """Depth Anything V2 Small relative depth output, explicitly NOT metric."""
    def __init__(self,weights,threads=2):
        import onnxruntime as ort
        opts=ort.SessionOptions(); opts.intra_op_num_threads=threads; opts.inter_op_num_threads=1
        self.model=ort.InferenceSession(str(weights),sess_options=opts,providers=['CPUExecutionProvider'])
        self.input=self.model.get_inputs()[0]
        self.output=self.model.get_outputs()[0]
    def infer(self,rgb):
        import cv2
        a=check_rgb(rgb)
        # Fixed square evaluation resize; not an aspect-preserving accuracy benchmark.
        h,w=self.input.shape[-2:]
        h=h if isinstance(h,int) else 518; w=w if isinstance(w,int) else 518
        x=cv2.resize(a,(w,h),interpolation=cv2.INTER_CUBIC).astype(np.float32)/255
        x=(x-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])
        y=self.model.run([self.output.name],{self.input.name:np.ascontiguousarray(x.transpose(2,0,1)[None])})[0].squeeze()
        if y.ndim!=2 or not np.isfinite(y).all(): raise ValueError('invalid depth result')
        return cv2.resize(y,(a.shape[1],a.shape[0]),interpolation=cv2.INTER_LINEAR)

if __name__=='__main__':
    import argparse,json,time
    from capture import capture_frames
    p=argparse.ArgumentParser(); p.add_argument('--weights',type=Path,default=Path('.local-models'))
    p.add_argument('--image',type=Path); p.add_argument('--model',choices=['pose','depth','both'],default='both')
    a=p.parse_args()
    if a.image:
        import cv2
        bgr=cv2.imread(str(a.image))
        if bgr is None: raise ValueError('invalid image')
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    else:
        rgb=np.zeros((480,640,3),np.uint8)
    report={}
    if a.model in ('pose','both'):
        try:
            m=PoseLite(a.weights/'pose_landmarker_lite.task'); t=time.perf_counter()
            result=m.infer(rgb); report['pose']={'people':len(result),'ms':(time.perf_counter()-t)*1000,'kind':'2d_image_keypoints'}
            m.close()
        except Exception as e: report['pose']={'error':str(e)}
    if a.model in ('depth','both'):
        try:
            m=RelativeDepthONNX(a.weights/'depth-anything-v2-small.onnx'); t=time.perf_counter()
            result=m.infer(rgb); report['depth']={'shape':list(result.shape),'range':[float(result.min()),float(result.max())],
              'ms':(time.perf_counter()-t)*1000,'kind':'relative_inferred'}
        except Exception as e: report['depth']={'error':str(e)}
    print(json.dumps(report,indent=2))
    if any('error' in item for item in report.values()): raise SystemExit(1)
