"""Rendered fiducial + optical flow and noncoplanar rigid geometry benchmark."""
import json
import time
import numpy as np
from vision import detect_markers,track_flow,rigid_pose

def run():
    import cv2
    cv2.setNumThreads(1)
    rng=np.random.default_rng(123)
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    a=np.full((480,640),230,np.uint8)
    for i,(x,y) in enumerate([(100,100),(350,160),(220,300)]):
        a[y:y+80,x:x+80]=cv2.aruco.generateImageMarker(dictionary,i,80)
    a=cv2.cvtColor(a,cv2.COLOR_GRAY2RGB)
    m=detect_markers(a)
    pts=np.concatenate(list(m.values()))
    errors=[]; flow_times=[]; valid_total=0; attempted=0; detections=0
    for dx,dy in [(2,1),(4,-3),(8,5),(12,-6)]:
        for sigma in [0.,2.,5.]:
            b=cv2.warpAffine(a,np.float32([[1,0,dx],[0,1,dy]]),(640,480),borderValue=(230,230,230))
            b=np.clip(b.astype(float)+rng.normal(0,sigma,b.shape),0,255).astype(np.uint8)
            detections+=len(detect_markers(b))
            t=time.perf_counter_ns()
            q,valid=track_flow(a,b,pts)
            flow_times.append((time.perf_counter_ns()-t)/1e6)
            errors.extend(np.linalg.norm(q[valid]-(pts[valid]+[dx,dy]),axis=1))
            attempted+=len(pts); valid_total+=int(valid.sum())
    # Noncoplanar marker constellation (known correspondences, not image detections).
    xyz=np.array([[x,y,z] for x in [-.10,.10] for y in [-.06,.06] for z in [-.04,.04]])
    k=np.array([[620.,0,320],[0,620.,240],[0,0,1.]])
    te=[]; re=[]; failures=0
    for i in range(60):
        rv=rng.uniform(-.4,.4,3); t=np.array([.1,-.05,rng.uniform(.7,1.8)])
        image,_=cv2.projectPoints(xyz,rv,t,k,None)
        uv=image.reshape(-1,2)+rng.normal(0,.3,(len(xyz),2))
        uv[i%len(xyz)]+=[30,-40]
        p=rigid_pose(xyz,uv,k)
        if p is None: failures+=1; continue
        R,tt,idx,rms=p
        ref,_=cv2.Rodrigues(rv)
        angle=np.arccos(np.clip((np.trace(R@ref.T)-1)/2,-1,1))
        te.append(float(np.linalg.norm(tt-t)*1000)); re.append(float(np.degrees(angle)))
    return {'marker_ids':sorted(m),'redetections':detections,'redetection_opportunities':36,
            'flow_valid':valid_total,'flow_attempted':attempted,'flow_p95_px':float(np.percentile(errors,95)),
            'flow_median_ms':float(np.median(flow_times)),
            'rigid_attempted':60,'rigid_failures':failures,'rigid_translation_p95_mm':float(np.percentile(te,95)),
            'rigid_rotation_p95_deg':float(np.percentile(re,95)),
            'note':'synthetic planar marker translations and separate noncoplanar PnP correspondences; not end-to-end HMD tracking'}

if __name__=='__main__':
    result=run()
    open('vision-baseline.json','w').write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
