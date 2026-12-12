"""Local frontal-face region preview. Not identity recognition or 6DoF."""
import numpy as np

class FacePreview:
    def __init__(self):
        import cv2
        self.detector=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
        if self.detector.empty():raise RuntimeError('face cascade unavailable')
    def infer(self,rgb):
        import cv2
        gray=cv2.equalizeHist(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))
        boxes=self.detector.detectMultiScale(gray,scaleFactor=1.1,minNeighbors=5,minSize=(48,48))
        return single_box(boxes,rgb.shape[1],rgb.shape[0])

def single_box(boxes,w,h):
    # Abstain if more than one candidate; do not select a person's identity.
    if len(boxes)!=1:return None
    x,y,a,b=map(int,boxes[0])
    if min(x,y)<0 or min(a,b)<1 or x+a>w or y+b>h:return None
    return [x,y,a,b]
