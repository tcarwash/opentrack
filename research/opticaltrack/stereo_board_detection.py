"""ChArUco diagnostics and conservative camera reflection discovery."""
import cv2
import numpy as np

def make_detector(board):
    params=cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMin=3
    params.adaptiveThreshWinSizeMax=43
    params.adaptiveThreshWinSizeStep=10
    params.minMarkerPerimeterRate=.015
    params.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.CharucoDetector(board,cv2.aruco.CharucoParameters(),params)

def detect_view(det,image,flip=False):
    im=cv2.flip(image,1) if flip else image
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    best=({},0)
    # Avoid resizing calibration coordinates; explicitly undo scale.
    for gray,scale in ((g,1.),(cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(g),1.),
                       (cv2.resize(g,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC),2.)):
        c,ids,_,mi=det.detectBoard(gray)
        pts={} if ids is None else {int(k):v.reshape(2)/scale for k,v in zip(ids.ravel(),c)}
        markers=0 if mi is None else len(mi)
        if (len(pts),markers)>(len(best[0]),best[1]):best=pts,markers
        if len(pts)>=min(16,len(det.getBoard().getChessboardCorners())):break
    # Bright phone screens can wash out dark marker borders. Decode markers
    # on thresholded images, but refine ChArUco corners on original gray.
    # Preserve agreement with baseline detections, never average inconsistent IDs.
    limit=len(det.getBoard().getChessboardCorners())
    if limit==8 and len(best[0])<limit:
        marker=cv2.aruco.ArucoDetector(det.getBoard().getDictionary(),det.getDetectorParameters())
        baseline=best[0]
        for z in (cv2.threshold(g,235,255,cv2.THRESH_BINARY)[1],
                  cv2.threshold(g,210,255,cv2.THRESH_BINARY)[1],
                  cv2.threshold(g,170,255,cv2.THRESH_BINARY)[1],
                  cv2.erode(g,np.ones((2,2),np.uint8)),
                  cv2.addWeighted(g,1.7,cv2.GaussianBlur(g,(0,0),1),-.7,0)):
            mc,mi,_=marker.detectMarkers(z)
            if mi is None or len(mi)<3:continue
            try:c,ids,_,_=det.detectBoard(g,None,None,mc,mi)
            except cv2.error:continue
            pts={} if ids is None else {int(k):v.reshape(2) for k,v in zip(ids.ravel(),c)}
            shared=baseline.keys()&pts.keys()
            if shared and max(np.linalg.norm(baseline[k]-pts[k]) for k in shared)>2:continue
            if len(pts)>len(best[0]):best=pts,len(mi)
            if len(best[0])==limit:break
    return im,best[0],best[1]

class BoardView:
    def __init__(self,det,minimum=10):
        self.det=det;self.minimum=minimum;self.flip=None;self.vote=None;self.votes=0
    def update(self,image):
        if self.flip is not None:
            im,p,m=detect_view(self.det,image,self.flip)
            return im,p,m,'corrected reflection' if self.flip else 'normal'
        a=detect_view(self.det,image,False)
        b=detect_view(self.det,image,True)
        n=[len(a[1]),len(b[1])]
        choice=n[1]>n[0]
        im,p,m=(b if choice else a)
        if max(n)>=self.minimum and abs(n[0]-n[1])>=max(3,self.minimum//2):
            if choice==self.vote:self.votes+=1
            else:self.vote=choice;self.votes=1
            if self.votes>=2:self.flip=choice
        else:self.votes=0;self.vote=None
        if self.flip is None:return im,{},m,f'checking orientation {n[0]}/{n[1]} corners'
        return im,p,m,'corrected reflection' if self.flip else 'normal'
