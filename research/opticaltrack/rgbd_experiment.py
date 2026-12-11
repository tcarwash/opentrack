"""Synthetic registered-depth recording and mixed-view reconstruction benchmark."""
import tempfile,json
from pathlib import Path
import numpy as np
from calibration import Calibration,CalibratedCamera
from spatial import Camera,JointObservation,reconstruct
from rgbd_capture import registered_mm,joint_observations,point_cloud
from rgbd_replay import write_frame,RGBDReplay
from pipeline import Landmark
from rgbd_policy import depth_preferred
from uncertainty import gated_reconstruct

def run():
    rng=np.random.default_rng(707)
    K=np.array([[120.,0,80],[0,120.,60],[0,0,1.]])
    a=CalibratedCamera(Camera('rgbd',K,np.eye(3),np.zeros(3)),160,120)
    b=CalibratedCamera(Camera('rgb',K,np.eye(3),[-.08,0,0]),160,120)
    cal=Calibration([a,b]);errors={'depth':[],'rgb':[],'mixed':[],'depth_preferred':[],'uncertainty_gated':[]};missing={k:0 for k in errors}
    rejected=0;truths=[];pixels=[]
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);cal.save(root/'cal.json');names=[]
        for i in range(90):
            p=np.array([.12*np.sin(i*.1),.08*np.cos(i*.13),1.8+.2*np.sin(i*.05)])
            u,_=a.camera.project(p);v,_=b.camera.project(p)
            z=np.full((120,160),p[2]*1000)+rng.normal(0,8,(120,160))
            mask=np.ones(z.shape,bool);x,y=np.rint(u).astype(int)
            if i%9==0:z[:,x+1:]+=500
            if i%11==0:mask[y,x]=False
            frame=registered_mm(a,np.zeros((120,160,3),np.uint8),z,mask,i/30,i/30+(.03 if i%13==0 else .002),cal.id)
            name=f'{i:03}.npz';write_frame(root/name,frame);names.append(name);truths.append(p)
            pixels.append((u+rng.normal(0,.25,2),v+rng.normal(0,.25,2)))
        manifest=root/'manifest.json';manifest.write_text(json.dumps({'schema':'opticaltrack.rgbd-replay','version':1,'calibration':'cal.json','frames':names,'depth_kind':'registered_optical_z_mm'}))
        cloud_count=0
        for i,f in enumerate(RGBDReplay(manifest)):
            u,v=pixels[i];p=truths[i]
            o=joint_observations(f,{'joint':Landmark(tuple(u))})['joint']
            other=JointObservation(b.camera,tuple(v),f.rgb_time_s)
            rejected+=o.depth_m is None
            results={'depth':reconstruct([o]),'rgb':reconstruct([JointObservation(a.camera,tuple(u),f.rgb_time_s),other]),'mixed':reconstruct([o,other]),'depth_preferred':depth_preferred([o,other]),'uncertainty_gated':gated_reconstruct([o,other])}
            for k,e in results.items():
                if e is None:missing[k]+=1
                else:errors[k].append(np.linalg.norm(e.position_m-p)*1000)
            if i==1:cloud_count=len(point_cloud(f,stride=4)[0])
    return {'frames':90,'depth_samples_rejected':rejected,'point_cloud_points':cloud_count,
        'modes':{k:{'available':len(v),'p95_error_mm':float(np.percentile(v,95)) if v else None} for k,v in errors.items()},
        'note':'Synthetic uniform depth surfaces, ideal registration, weak 8 cm stereo baseline, deliberate holes/boundaries/skew. Not real Kinect accuracy.'}
if __name__=='__main__':
    r=run();Path('rgbd-baseline.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
