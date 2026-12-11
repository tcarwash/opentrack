"""Rendered rigid-marker fixture test; no physical headset or controller."""
import json
from pathlib import Path
import cv2
import numpy as np
from calibration import CalibratedCamera
from spatial import Camera
from rigid_tracking import estimate_image,fuse
from marker_calibration import marker_corners
from segment_frames import rotation_distance

def run():
    cv2.setNumThreads(2)
    K=np.array([[960.,0,480],[0,960.,360],[0,0,1.]])
    # Two parallel front-facing marker planes offset in depth.
    # This is a generic test fixture; not an Oculus physical model.
    model={10:marker_corners([-.09,0,.025],[1,0,0],[0,-1,0],.11),
           11:marker_corners([.09,0,-.025],[1,0,0],[0,-1,0],.11),
           12:marker_corners([0,.14,.015],[1,0,0],[0,-1,0],.10)}
    cameras=[CalibratedCamera(Camera(str(i),K,np.eye(3),np.array([shift,0,0.])),960,720) for i,shift in enumerate((-.12,.12))]
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    rng=np.random.default_rng(124)
    errors=[];angles=[];missing=0;single_rejected=0
    for i in range(36):
        r=cv2.Rodrigues(np.array([.12*np.sin(i*.2),.22*np.cos(i*.15),.15*np.sin(i*.3)]))[0]
        p=np.array([.05*np.sin(i*.2),.04*np.cos(i*.2),.85+.12*np.sin(i*.1)])
        es=[]
        for c in cameras:
            img=np.full((720,960),255,np.uint8)
            for j,corners in model.items():
                uv=np.array([c.camera.project(r@x+p)[0] for x in corners],np.float32)
                a=cv2.aruco.generateImageMarker(dictionary,j,180)
                H=cv2.getPerspectiveTransform(np.array([[0,0],[179,0],[179,179],[0,179]],np.float32),uv)
                img=np.minimum(img,cv2.warpPerspective(a,H,(960,720),flags=cv2.INTER_NEAREST,borderValue=255))
            img=np.clip(img.astype(float)+rng.normal(0,2,img.shape),0,255).astype(np.uint8)
            e=estimate_image(c,model,cv2.cvtColor(img,cv2.COLOR_GRAY2RGB),i/30)
            if e is not None:es.append(e)
        if len(es)!=2:
            missing+=1;continue
        e=fuse(es)
        if e is None:missing+=1;continue
        errors.append(np.linalg.norm(e.position_m-p)*1000)
        angles.append(np.degrees(rotation_distance(e.rotation,r)))
    return {'frames':36,'two_view_accepted':len(errors),'unavailable':missing,
            'position_p95_mm':float(np.percentile(errors,95)) if errors else None,
            'orientation_p95_deg':float(np.percentile(angles,95)) if angles else None,
            'note':'Rendered generic rigid fixture; ideal camera calibration, mild image noise; no HMD/controller geometry validation.'}
if __name__=='__main__':
    r=run();Path('rigid-baseline.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
