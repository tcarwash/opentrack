"""Live ChArUco calibration for two webcams. Board stationary per capture."""
import argparse,json,time,base64
from pathlib import Path
import cv2,numpy as np
from calibration import Calibration,CalibratedCamera
from spatial import Camera
from stereo_capture import StereoCapture,roles
from stereo_board_detection import make_detector,BoardView
from stereo_debug import DebugRecorder
from stereo_pose_capture import PoseCapture
import os

SIZE=(640,480)
def board(square_m=.025,phone=False,variant=0):
    if not .005<=square_m<=.15:raise ValueError('invalid square size')
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if type(variant) is not int or not 0<=variant<3 or (variant and not phone):raise ValueError('invalid board variant')
    if phone:return cv2.aruco.CharucoBoard((5,3),square_m,square_m*.72,dictionary,np.arange(variant*17,variant*17+7,dtype=np.int32))
    return cv2.aruco.CharucoBoard((7,5),square_m,square_m*.72,dictionary)
def generate(path,phone=False):
    b=board(phone=phone);cols,rows=b.getChessboardSize();im=b.generateImage((cols*200,rows*200),marginSize=0,borderBits=1)
    ok,buf=cv2.imencode('.png',im)
    if not ok:raise RuntimeError('board encode failed')
    # Nominal square 25 mm; always measure actual printed/displayed width.
    w,h=cols*25,rows*25
    Path(path).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{w+10}mm" height="{h+10}mm" viewBox="0 0 {w+10} {h+10}"><rect width="{w+10}" height="{h+10}" fill="white"/><image x="5" y="5" width="{w}" height="{h}" xlink:href="data:image/png;base64,'+base64.b64encode(buf).decode()+'"/></svg>')
def detect(det,im):
    c,ids,_,_=det.detectBoard(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
    if ids is None:return {}
    return {int(k):v.reshape(2) for k,v in zip(ids.ravel(),c)}
def object_points(b,ids):
    return b.getChessboardCorners()[ids].astype(np.float32)
def required_corners(b):
    return 6 if len(b.getChessboardCorners())==8 else 10
def view_arrays(b,pair):
    ids=sorted(set(pair[0])&set(pair[1]))
    if len(ids)<required_corners(b):raise ValueError(f'need {required_corners(b)}+ common corners')
    if np.linalg.matrix_rank(object_points(b,ids)[:,:2]-object_points(b,ids)[:,:2].mean(axis=0))<2:raise ValueError('collinear board corners')
    return object_points(b,ids),*[np.asarray([v[k] for k in ids],np.float32).reshape(-1,1,2) for v in pair]
def reproj(obj,uv,k,d,r,t):
    pred=cv2.projectPoints(obj,r,t,k,d)[0]
    return float(np.sqrt(np.mean(np.sum((pred.reshape(-1,2)-uv.reshape(-1,2))**2,axis=1))))
def fit(views,b,size=SIZE):
    if len(views)<16:raise ValueError('need at least 16 varied stationary board positions (24 recommended)')
    samples=[view_arrays(b,p) for p in views]
    train=[x for i,x in enumerate(samples) if i%4!=0];check=[x for i,x in enumerate(samples) if i%4==0]
    if len(b.getChessboardCorners())==8:
        from stereo_phone_fit import fit_phone
        (k1,d1,k2,d2,R,T),report=fit_phone(train,check,size)
        if not report['accepted']:return None,report
        B=np.diag([1.,-1.,-1.])
        cal=Calibration([CalibratedCamera(Camera('front',k1,B,np.zeros(3)),*size,tuple(d1.ravel())),CalibratedCamera(Camera('side',k2,R@B,T),*size,tuple(d2.ravel()))])
        return cal,report
    obj=[x[0] for x in train];images=[[x[i+1] for x in train] for i in range(2)]
    Ks=[];ds=[];reports=[]
    for uv in images:
        rms,k,d,rv,tv=cv2.calibrateCamera(obj,uv,size,None,None)
        normals=np.array([cv2.Rodrigues(r)[0][:,2] for r in rv])
        spread=float(np.degrees(np.arccos(np.clip(np.min(normals@normals.T),-1,1))))
        span=np.ptp(np.concatenate(uv).reshape(-1,2),axis=0)/size
        Ks.append(k);ds.append(d);reports.append({'rms_px':float(rms),'normal_spread_deg':spread,'coverage':span.tolist()})
    rms,k1,d1,k2,d2,R,T,_,_=cv2.stereoCalibrate(obj,*images,Ks[0],ds[0],Ks[1],ds[1],size,flags=cv2.CALIB_FIX_INTRINSIC)
    T=T.ravel()
    cross=[]
    for o,u,v in check:
        # Predict held-out view in camera B using only pose solved in A, and reverse.
        for a,buv,ka,da,kb,db,rot,tr in [(u,v,k1,d1,k2,d2,R,T),(v,u,k2,d2,k1,d1,R.T,-R.T@T)]:
            ok,rv,t=cv2.solvePnP(o,a,ka,da)
            if not ok:raise ValueError('holdout pose failed')
            rb=rot@cv2.Rodrigues(rv)[0];tb=rot@t.ravel()+tr
            cross.append(reproj(o,buv,kb,db,cv2.Rodrigues(rb)[0],tb))
    baseline=float(np.linalg.norm(T));accepted=(.05<=baseline<=2.5 and rms<=1.2 and max(cross)<=2.5 and all(r['rms_px']<=1 and r['normal_spread_deg']>=25 and min(r['coverage'])>=.50 for r in reports))
    report={'accepted':bool(accepted),'fit_views':len(train),'holdout_views':len(check),'stereo_rms_px':float(rms),'holdout_cross_max_rms_px':max(cross),'baseline_m':baseline,'cameras':reports,'clock':'stationary board; host-arrival pairs, not exposure synchronization'}
    if not accepted:return None,report
    # World +Y up; front optical axis is world -Z.
    B=np.diag([1.,-1.,-1.])
    cal=Calibration([CalibratedCamera(Camera('front',k1,B,np.zeros(3)),*size,tuple(d1.ravel())),CalibratedCamera(Camera('side',k2,R@B,T),*size,tuple(d2.ravel()))])
    return cal,report
def load_poses(path,b,square_mm,focus,identities):
    if path.stat().st_size>1024*1024:raise ValueError('pose checkpoint too large')
    d=json.loads(path.read_text())
    if (d.get('version')!=1 or d.get('board_size')!=list(b.getChessboardSize())
            or not np.isclose(d.get('square_mm',0),square_mm,rtol=1e-6,atol=1e-6)
            or d.get('focus')!=focus or d.get('identities')!=identities):
        raise ValueError('checkpoint board size, physical scale, focus or camera identities differ')
    reflected=d.get('reflected')
    if not isinstance(reflected,list) or len(reflected)!=2 or any(type(v) is not bool for v in reflected):
        raise ValueError('invalid checkpoint reflection settings')
    raw=d.get('views')
    if not isinstance(raw,list) or not 1<=len(raw)<=48:raise ValueError('invalid checkpoint pose count')
    views=[]
    for pair in raw:
        if not isinstance(pair,list) or len(pair)!=2:raise ValueError('invalid camera pair')
        rows=[]
        for cam in pair:
            if not isinstance(cam,dict):raise ValueError('invalid camera points')
            points={}
            for k,v in cam.items():
                i=int(k);q=np.asarray(v,np.float32)
                if str(i)!=k or not 0<=i<len(b.getChessboardCorners()) or q.shape!=(2,) or not np.isfinite(q).all() or np.any(q<0) or np.any(q>=SIZE):raise ValueError('invalid saved corner')
                points[i]=q
            rows.append(points)
        view_arrays(b,rows)
        views.append(rows)
    return views,reflected

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--resume',action='store_true',help='continue saved poses with unchanged camera placement, focus, board and scale');p.add_argument('--manual',action='store_true',help='disable automatic pose capture');p.add_argument('--phone-board',action='store_true',help='use 5x3 phone target rather than 7x5 original');p.add_argument('--board',type=Path,help='generate printable SVG and exit');units=p.add_mutually_exclusive_group();units.add_argument('--phone-session',action='store_true',help='use measured target last sent by phone calibration page');units.add_argument('--square-mm',type=float);units.add_argument('--square-inch','--square-inches',type=float,help='measured width of one checkerboard square in inches');units.add_argument('--board-width-inch',type=float,help='width of entire checkerboard, excluding margin');p.add_argument('--record-seconds',type=int,default=0,help='record 1–60 seconds of paired raw images locally on startup; J also records');p.add_argument('--debug-dir',type=Path,default=Path('debug/stereo'));p.add_argument('--output',type=Path,default=Path('stereo-cal.json'));p.add_argument('--devices',nargs=2,metavar=('FRONT','SIDE'),help='two V4L device paths in calibration role order');p.add_argument('--focus',nargs=2,type=int,default=[0,0]);a=p.parse_args()
    if a.board:generate(a.board,a.phone_board);print('Print at 100%, measure squares:',a.board);return
    sequence=False;phone_session_id=None
    if a.phone_session:
        path=Path.home()/'.cache/opticaltrack/phone-target.json'
        try:
            if path.stat().st_size>4096:raise ValueError('invalid phone target file')
            target=json.loads(path.read_text())
            if target.get('version')!=1 or target.get('target') not in ('phone','standard','sequence') or target.get('source') not in ('card','ruler'):raise ValueError('send a measured ChArUco target from phone first')
            sequence=target['target']=='sequence'
            a.phone_board=target['target'] in ('phone','sequence')
            if sequence:
                import re
                phone_session_id=target.get('session_id','')
                if not isinstance(phone_session_id,str) or not re.fullmatch(r'[0-9a-f]{32}',phone_session_id):raise ValueError('send a new sequence from phone first')
            cols=5 if a.phone_board else 7
            if target['board_size']!=([5,3] if a.phone_board else [7,5]) or not np.isclose(target['board_width_mm']/cols,target['square_mm']):raise ValueError('invalid target dimensions')
            a.square_mm=float(target['square_mm'])
            print('Phone target:',target['target'],'| reference:',target['source'],'| saved',time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(target['saved_unix_s'])),flush=True)
        except (OSError,ValueError,TypeError,KeyError) as e:p.error(str(e))
    square_mm=a.square_mm if a.square_mm is not None else a.square_inch*25.4 if a.square_inch is not None else a.board_width_inch*25.4/(5 if a.phone_board else 7) if a.board_width_inch is not None else None
    if not 0<=a.record_seconds<=60:p.error('record-seconds must be 0–60')
    if square_mm is None or not 5<=square_mm<=150:p.error('provide measured --square-mm or --square-inch (5–150 mm equivalent)')
    print(f'Checkerboard square: {square_mm:.3f} mm ({square_mm/25.4:.4f} inches)',flush=True)
    meta=a.output.with_suffix('.rig.json')
    if a.output.exists() or meta.exists():p.error('choose new output path')
    b=board(square_mm/1000,a.phone_board);minimum=required_corners(b);det=make_detector(b);views_det=[BoardView(det,minimum),BoardView(det,minimum)];mirror_preview=True;devices=roles(a.devices);session=PoseCapture(minimum);views=session.views;auto=not a.manual;note='Hold phone still, then move to next position';cv2.setNumThreads(2)
    checkpoint=a.output.with_suffix('.poses.json')
    if a.resume:
        try:
            old,reflected=load_poses(checkpoint,b,square_mm,a.focus,[n for d,n in devices])
        except (OSError,ValueError,TypeError,KeyError,IndexError) as e:p.error(str(e))
        views.extend(old)
        for v,flip in zip(views_det,reflected):v.flip=flip
        note=f'Resumed {len(views)} poses; move and tilt phone'
        print(note,flush=True)
    elif checkpoint.exists():p.error('use --resume with unchanged rig, or choose a new --output path; existing poses retained')
    pattern_variants=[0]*len(views)
    if a.resume:
        saved=json.loads(checkpoint.read_text()).get('pattern_variants',pattern_variants)
        if not isinstance(saved,list) or len(saved)!=len(views) or any(type(i) is not int or not 0<=i<3 for i in saved):p.error('invalid saved pattern variants')
        pattern_variants=saved
    variant=0
    def update_sequence(status='waiting'):
        nonlocal variant,views_det
        if not sequence:return
        next_variant=len(views)%3
        if next_variant!=variant:
            fresh=make_detector(board(square_mm/1000,True,next_variant))
            previous=views_det
            views_det=[BoardView(fresh,minimum),BoardView(fresh,minimum)]
            for new,old in zip(views_det,previous):new.flip=old.flip
            session.reset()
            variant=next_variant
        progress=Path.home()/'.cache/opticaltrack/phone-progress.json'
        tmp=progress.with_suffix('.tmp')
        tmp.parent.mkdir(parents=True,exist_ok=True)
        tmp.write_text(json.dumps({'version':1,'session_id':phone_session_id,'poses':len(views),'variant':variant,'status':status}))
        os.replace(tmp,progress)
    def save_pose():
        pattern_variants.append(variant)
        tmp=checkpoint.with_suffix('.tmp');tmp.write_text(json.dumps({'version':1,'square_mm':square_mm,'board_size':list(b.getChessboardSize()),'focus':a.focus,'identities':[n for d,n in devices],'reflected':[v.flip for v in views_det],'pattern_variants':pattern_variants,'views':[[{str(k):np.asarray(v).tolist() for k,v in cam.items()} for cam in pair] for pair in views]},indent=2,allow_nan=False));os.replace(tmp,checkpoint)
        print(f'CAPTURED POSE {len(views)}/24 | pattern {variant+1} | saved {checkpoint}',flush=True)
        update_sequence()
    recorder=None
    def start_recording(seconds):
        return DebugRecorder(a.debug_dir,seconds,metadata={'camera_identities':[n for d,n in devices],'focus':a.focus,'square_mm':square_mm,'board_size':list(b.getChessboardSize()),'image_size':list(SIZE)})
    try:
        update_sequence()
        with StereoCapture([d for d,n in devices],focus=a.focus) as cap:
            while True:
                pair=cap.pair(max_skew=.12,timeout=.1)
                if recorder:recorder.tick()
                if pair is None:
                    key=cv2.waitKey(1)&255
                    if key in (27,ord('q')):break
                    if key==ord('j') and recorder and not recorder.closed:recorder.close()
                    continue
                now=time.monotonic();rows=[v.update(f.image) for v,f in zip(views_det,pair)];images=[r[0].copy() for r in rows];corners=[r[1] for r in rows]
                if a.record_seconds and recorder is None:recorder=start_recording(a.record_seconds)
                if recorder and not recorder.closed:recorder.add(pair,rows)
                ids=set(corners[0])&set(corners[1])
                ready=session.update(corners,now)
                if auto and ready and session.capture():
                    save_pose();note=f'CAPTURED POSE {len(views)} - move or tilt';ready=False
                for j,im in enumerate(images):
                    for k,v in corners[j].items():cv2.circle(im,tuple(v.round().astype(int)),3,(80,240,120),-1)
                    if mirror_preview:im=cv2.flip(im,1);images[j]=im
                    for i,line in enumerate([('Front' if j==0 else 'Side')+f' | markers {rows[j][2]} | corners {len(corners[j])} | shared {len(ids)}',rows[j][3]+f' | views {len(views)}/24 | M mirror preview',session.status+' | '+('AUTO' if auto else 'MANUAL')+' | A toggle | F fit | Q quit',note,recorder.status() if recorder else 'J record 15s debug clip locally']):
                        cv2.putText(im,line[:90],(8,19+19*i),cv2.FONT_HERSHEY_SIMPLEX,.44,(0,0,0),3,cv2.LINE_AA)
                        cv2.putText(im,line[:90],(8,19+19*i),cv2.FONT_HERSHEY_SIMPLEX,.44,(255,255,255),1,cv2.LINE_AA)
                    cv2.rectangle(im,(8,119),(248,131),(50,50,50),-1)
                    cv2.rectangle(im,(8,119),(8+int(240*session.progress),131),(60,220,90),-1)
                    cv2.putText(im,f'POSES {len(views):02d}/24',(8,168),cv2.FONT_HERSHEY_SIMPLEX,.85,(0,0,0),4)
                    cv2.putText(im,f'POSES {len(views):02d}/24',(8,168),cv2.FONT_HERSHEY_SIMPLEX,.85,(80,255,120),2)
                cv2.imshow('OpticalTrack Stereo Calibration',np.hstack(images));key=cv2.waitKey(1)&255
                if key in (27,ord('q')):break
                if key==ord('j'):
                    if recorder and not recorder.closed:recorder.close()
                    else:recorder=start_recording(15)
                if key==ord('m'):mirror_preview=not mirror_preview
                if key==ord('a'):auto=not auto
                if key==32 and not auto:
                    if ready and session.capture():save_pose();note=f'CAPTURED POSE {len(views)} - move or tilt'
                    else:note=session.status
                if key==ord('f'):
                    try:
                        cal,report=fit(views,b);print(json.dumps(report,indent=2),flush=True)
                        if cal:
                            cal.save(a.output);meta.write_text(json.dumps({'version':1,'calibration_id':cal.id,'identities':[n for d,n in devices],'focus':a.focus,'size':list(SIZE),'board_size':list(b.getChessboardSize()),'reflected':[bool(v.flip) for v in views_det],'report':report},indent=2));print('Saved',a.output,flush=True);update_sequence('complete');break
                        note='Rejected; add more diverse board views'
                    except (ValueError,cv2.error) as e:note=str(e)
    finally:
        if recorder:recorder.close()
        cv2.destroyAllWindows()
if __name__=='__main__':main()
