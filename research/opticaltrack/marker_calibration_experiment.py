"""End-to-end rendered room-marker detection and held-out extrinsic validation."""
import json
import numpy as np
import cv2
from marker_calibration import marker_corners,fit_image
from segment_frames import rotation_distance

def scene():
    K=np.array([[900.,0,480],[0,900.,360],[0,0,1.]])
    r=cv2.Rodrigues(np.array([.035,-.025,.018]))[0]@np.diag([1.,-1.,-1.])
    t=np.array([.02,-.01,3.])
    rv=cv2.Rodrigues(r)[0]
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    world={}; image=np.full((720,960),255,np.uint8)
    for i in range(6):
        x=(-.75,0,.75)[i%3]; y=.46 if i<3 else -.46
        z=(.20,-.23,.08,-.17,.24,-.05)[i]
        world[i]=marker_corners([x,y,z],[1,0,0],[0,1,0],.25)
        uv=cv2.projectPoints(world[i],rv,t,K,None)[0].reshape(4,2).astype(np.float32)
        a=cv2.aruco.generateImageMarker(dictionary,i,180)
        h=cv2.getPerspectiveTransform(np.array([[0,0],[179,0],[179,179],[0,179]],np.float32),uv)
        warped=cv2.warpPerspective(a,h,(960,720),flags=cv2.INTER_NEAREST,borderValue=255)
        image=np.minimum(image,warped)
    return cv2.cvtColor(image,cv2.COLOR_GRAY2RGB),K,r,t,world

def run():
    img,K,r,t,world=scene()
    fit=fit_image(img,'room-camera',K,(0.,)*5,world,[0,1,2],[3,4,5])
    if fit is None: raise RuntimeError('rendered marker fit rejected')
    c=fit.calibration.camera
    bad=dict(world); bad[5]=world[5]+[.08,0,0]
    return {'fit_inliers':fit.fit_inliers,'fit_rms_px':fit.fit_rms_px,
        'heldout_rms_px':fit.validation_rms_px,'heldout_max_px':fit.validation_max_px,
        'camera_center_error_mm':float(np.linalg.norm(-c.R.T@c.t-(-r.T@t))*1000),
        'rotation_error_deg':float(np.degrees(rotation_distance(r,c.R))),
        'bad_holdout_rejected':fit_image(img,'room-camera',K,(0.,)*5,bad,[0,1,2],[3,4,5]) is None,
        'note':'Rendered markers with known noncoplanar world corners, not surveyed physical calibration.'}
if __name__=='__main__':
    report=run()
    open('marker-calibration-baseline.json','w').write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
