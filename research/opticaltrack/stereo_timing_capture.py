"""Observe unique phone markers independently in two live camera streams."""
import argparse,json,time,os
from pathlib import Path
import cv2,numpy as np
from stereo_capture import StereoCapture,roles
from stereo_timing import STATES,analyze
from stereo_preview import label

def detector():
    p=cv2.aruco.DetectorParameters()
    p.minMarkerPerimeterRate=.02
    p.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100),p)

def read_id(det,im):
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    for z in (g,cv2.createCLAHE(2.,(8,8)).apply(g)):
        corners,ids,_=det.detectMarkers(z)
        if ids is None:continue
        valid=[(int(k),c.reshape(4,2)) for k,c in zip(ids.ravel(),corners)
               if 0<=k<STATES and abs(cv2.contourArea(c))>=400]
        if len(valid)==1:return valid[0]
        if len(valid)>1:return None,None
    return None,None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--devices',nargs=2);p.add_argument('--focus',nargs=2,type=int,default=[0,0])
    p.add_argument('--seconds',type=float,default=60);p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'debug/stereo'/('timing-'+time.strftime('%Y%m%d-%H%M%S')+'.json'))
    p.add_argument('--no-window',action='store_true');p.add_argument('--backend',choices=('opencv','native'),default='opencv')
    a=p.parse_args()
    if not 5<=a.seconds<=120:p.error('seconds must be 5..120')
    a.output=a.output.resolve()
    if a.output.exists():p.error('choose a new output path')
    ds=roles(a.devices);dets=[detector(),detector()]
    samples=[[],[]];native_samples=[[],[]];seen=[0,0];display=[None,None];lost=[0,0];started=time.monotonic();last_render=0.;last_status=0.
    cv2.setNumThreads(2)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    def save(status,error=None):
        try:report=analyze(*samples)
        except ValueError as e:report={'accepted':False,'reason':str(e),'exposure_sync_verified':False}
        report.update({'status':status,'capture_error':error,'camera_identities':[n for d,n in ds],
                       'focus':a.focus,'queue_dropped':lost,'sample_counts':[len(x) for x in samples],
                       'decoded_counts':[sum(k is not None for _,k in x) for x in samples],
                       'clock':'host monotonic arrival relative to run start'})
        report['backend']=a.backend
        if a.backend=='native':
            try:
                driver=[[(row['timestamp_s'],row['id']) for row in stream if row['kind']=='monotonic-soe'] for stream in native_samples]
                if any(len(x)!=len(y) for x,y in zip(driver,samples)):raise ValueError('not all frames have monotonic SOE timestamps')
                r=analyze(*driver);r['kind']='relative_optical_driver_soe'
                r['interpretation']='side driver timestamp minus front driver timestamp; optical validation, not hardware sync'
                if status!='complete':r['accepted']=False
            except ValueError as e:r={'accepted':False,'reason':str(e),'exposure_sync_verified':False}
            report['driver_timing']=r
            report['driver_to_dequeue_ms']=[{str(q):float(np.percentile([(row['arrival_s']-row['timestamp_s'])*1000 for row in stream],q)) for q in (10,50,90,99)} if stream and all(row['kind']=='monotonic-soe' for row in stream) else {} for stream in native_samples]
            report['driver_sequence_gaps']=[sum(max(0,b['sequence']-a['sequence']-1) for a,b in zip(stream,stream[1:])) for stream in native_samples]
        if status!='complete':report['accepted']=False
        tmp=a.output.with_suffix('.tmp')
        with tmp.open('w') as f:json.dump({'report':report,'samples':samples,'native_samples':native_samples},f,indent=2,allow_nan=False)
        os.chmod(tmp,0o600);os.replace(tmp,a.output)
        return report
    # Reserve the path immediately; keep a recoverable snapshot each 2 s.
    with a.output.open('x'):pass
    save('recording')
    print('Saving samples to',a.output,flush=True)
    status='complete';error=None
    print('Open phone timing page, hold marker 0 in both views, then Start sequence. Q stops and analyzes.',flush=True)
    try:
        with StereoCapture([d for d,n in ds],focus=a.focus,backend=a.backend) as cap:
            while time.monotonic()-started<a.seconds:
                with cap.cv:
                    if cap.errors:raise RuntimeError(str(cap.errors))
                    batches=[list(q) for q in cap.queues]
                for j,batch in enumerate(batches):
                    for f in batch:
                        if f.seq<=seen[j]:continue
                        lost[j]+=max(0,f.seq-seen[j]-1);seen[j]=f.seq
                        k,c=read_id(dets[j],f.image)
                        samples[j].append((f.arrival-started,k))
                        if a.backend=='native':
                            native_samples[j].append({'timestamp_s':f.driver_timestamp-started,'arrival_s':f.arrival-started,'sequence':f.driver_sequence,'kind':f.driver_kind,'flags':f.driver_flags,'id':k})
                        im=f.image.copy()
                        if c is not None:cv2.polylines(im,[c.round().astype(np.int32)],True,(80,255,100),2)
                        display[j]=(im,k)
                now=time.monotonic()
                if now-last_status>=2:
                    print('ids',[d[1] if d else None for d in display],'frames',seen,flush=True);last_status=now
                    save('recording')
                if not a.no_window:
                    if now-last_render>=.05:
                        ims=[]
                        for j,d in enumerate(display):
                            im=d[0].copy() if d else np.zeros((480,640,3),np.uint8)
                            label(im,[('Front' if j==0 else 'Side')+f' | marker {d[1] if d else None}',f'Frames {seen[j]} | missed queue frames {lost[j]}',f'{max(0,a.seconds-(now-started)):.0f}s left | Q finish'])
                            ims.append(im)
                        cv2.imshow('OpticalTrack timing diagnostic',np.hstack(ims));last_render=now
                    if cv2.waitKey(1)&255 in (27,ord('q')):break
                time.sleep(.005)
    except KeyboardInterrupt:
        status='interrupted'
    except Exception as e:
        status='error';error=f'{type(e).__name__}: {e}'
    finally:
        report=save(status,error)
        cv2.destroyAllWindows()
    print(json.dumps(report,indent=2),flush=True);print('Saved timing diagnostic',a.output,flush=True)
    if status=='error':raise SystemExit(1)
if __name__=='__main__':main()
