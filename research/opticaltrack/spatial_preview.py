"""Standalone offline rigid fixture and registered RGB-D preview sources."""
import base64,time
import numpy as np
from calibration import Calibration,CalibratedCamera
from spatial import Camera
from marker_calibration import marker_corners
from rigid_tracking import estimate_image,fuse
from rgbd_capture import registered_mm,point_cloud
from rgbd_replay import RGBDReplay

def jpeg(rgb):
    import cv2
    ok,a=cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,75])
    if not ok:raise RuntimeError('JPEG encoding failed')
    return base64.b64encode(a).decode('ascii')

def row(cal,i,t,mode,cams,tick):
    return {'mode':mode,'sequence':i,'capture_s':t,'calibration_id':cal.id,
      'calibration_kind':'synthetic' if mode.endswith('_demo') else 'recorded',
      'camera_count':len(cal.cameras),'matched':None,'cameras':cams,
      'observations':{},'tracks':{},'edges':[],'processing_ms':(time.perf_counter()-tick)*1000,
      'vr_output':False,'clock_note':'offline source; no live exposure validation'}

class RigidDemo:
    def __init__(self,limit=1800):
        self.limit=limit
        # Camera optical axes point toward -Z in the Y-up world.
        K=[[960,0,480],[0,960,360],[0,0,1]]
        R=np.diag([1.,-1.,-1.])
        self.cal=Calibration([CalibratedCamera(Camera(str(i),K,R,[shift,1.,1.8]),960,720) for i,shift in enumerate((-.12,.12))])
        self.model={10:marker_corners([-.09,0,.025],[1,0,0],[0,1,0],.11),
                    11:marker_corners([.09,0,-.025],[1,0,0],[0,1,0],.11),
                    12:marker_corners([0,.14,.015],[1,0,0],[0,1,0],.10)}
    def __iter__(self):
        import cv2
        from vision import detect_markers
        cv2.setNumThreads(2)
        dic=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        tiles={j:cv2.aruco.generateImageMarker(dic,j,180) for j in self.model}
        corners=np.array([[0,0],[179,0],[179,179],[0,179]],np.float32)
        for i in range(self.limit):
            tick=time.perf_counter();t=i/30;cams=[];est=[]
            r=cv2.Rodrigues(np.array([.12*np.sin(t*5),.2*np.cos(t*3),.1*np.sin(t*4)]))[0]
            p=np.array([.1*np.sin(t*3),1.+.06*np.cos(t*4),.8+.1*np.sin(t*2)])
            for c in self.cal.cameras:
                im=np.full((c.height,c.width),255,np.uint8)
                for j,pts in self.model.items():
                    # Inject missing support periodically in one camera.
                    if c.camera.camera_id=='1' and i%17==8 and j!=10:continue
                    uv=np.array([c.camera.project(r@x+p)[0] for x in pts],np.float32)
                    H=cv2.getPerspectiveTransform(corners,uv)
                    im=np.minimum(im,cv2.warpPerspective(tiles[j],H,(c.width,c.height),flags=cv2.INTER_NEAREST,borderValue=255))
                rgb=cv2.cvtColor(im,cv2.COLOR_GRAY2RGB)
                e=estimate_image(c,self.model,rgb,t)
                if e is not None:est.append(e)
                detected=detect_markers(rgb)
                cams.append({'id':c.camera.camera_id,'width':c.width,'height':c.height,'jpeg':jpeg(rgb),
                  'capture_s':t,'uncertainty_s':0.,'landmarks':{f'{j}:{k}':x.tolist() for j,v in detected.items() for k,x in enumerate(v)},
                  'landmark_kind':'marker corners'})
            e=fuse(est) if len(est)>=2 else None
            result=row(self.cal,i,t,'rigid_demo',cams,tick)
            result['matched']=list(e.camera_ids) if e else []
            result['rigid_poses']={} if e is None else {'fixture':{'p':e.position_m.tolist(),'R':e.rotation.tolist(),
               'kind':e.kind,'cameras':list(e.camera_ids),'rms_px':e.rms_px}}
            yield result

class DepthPreview:
    def __init__(self,manifest=None,limit=1800):
        self.limit=limit
        if manifest:
            self.replay=RGBDReplay(manifest);self.cal=self.replay.cal
        else:
            self.replay=None
            c=CalibratedCamera(Camera('depth-demo',[[240,0,160],[0,240,120],[0,0,1]],np.diag([1.,-1.,-1.]),[0,1.,3.]),320,240)
            self.cal=Calibration([c])
    def _demo(self):
        c=self.cal.cameras[0];y,x=np.indices((c.height,c.width))
        for i in range(self.limit):
            t=i/30
            blob=((x-160-35*np.sin(t*2))/55)**2+((y-120)/75)**2<1
            z=np.where(blob,1800+120*np.cos(t),2500.)
            valid=(x%19!=0)&(y%23!=0)
            rgb=np.stack([np.where(blob,40,30),np.where(blob,170,55),np.where(blob,210,65)],axis=-1).astype(np.uint8)
            yield registered_mm(c,rgb,z,valid,t,t+(.03 if i%19==9 else .002),self.cal.id)
    def __iter__(self):
        last=-np.inf
        for i,f in enumerate(self.replay if self.replay is not None else self._demo()):
            if i>=self.limit:break
            if f.rgb_time_s<=last:raise ValueError('preview requires globally increasing RGB timestamps; use one ordered depth stream')
            last=f.rgb_time_s;tick=time.perf_counter()
            stride=max(4,int(np.ceil(np.sqrt(f.camera.width*f.camera.height/4000))))
            xyz,rgb=point_cloud(f,stride=stride)
            if len(xyz)>4000:xyz,rgb=xyz[:4000],rgb[:4000]
            cam={'id':f.camera.camera.camera_id,'width':f.camera.width,'height':f.camera.height,
                 'jpeg':jpeg(f.rgb),'capture_s':f.rgb_time_s,'uncertainty_s':None,'landmarks':{},
                 'landmark_kind':'registered RGB-D'}
            result=row(self.cal,i,f.rgb_time_s,'rgbd_replay' if self.replay is not None else 'rgbd_demo',[cam],tick)
            result['point_cloud']={'xyz_m':np.round(xyz,4).tolist(),'rgb':rgb.tolist(),
                 'kind':'registered_depth_surface','valid_fraction':float(np.mean(f.valid)),
                 'skew_s':abs(f.rgb_time_s-f.depth_time_s),'stride':stride}
            yield result
