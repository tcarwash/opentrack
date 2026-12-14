"""Two-camera 2D and provisional 3D tracking, local preview only."""
import argparse,json,time
from collections import deque
from stereo_display import DisplayHold
from pathlib import Path
import cv2,numpy as np
from stereo_capture import StereoCapture,roles
from calibration import Calibration
from stereo_tracking import points,hands
from hand_live import HandLive,EDGES
from head_preview import HeadPreview
from flight_hand_preview import draw_hands

class Detector:
    def __init__(self,mode,fast=False):
        self.hand=HandLive(close_range=True,fast_search=fast) if mode in ('hands','both') else None
        self.face=HeadPreview() if mode in ('head','both') else None
    def infer(self,frame):
        rgb=cv2.cvtColor(frame.image,cv2.COLOR_BGR2RGB)
        hs=self.hand.detect(rgb) if self.hand else []
        face=self.face.infer(rgb,frame.arrival) if self.face else None
        # Face identity is not established if there are multiple candidates.
        if self.face and self.face.candidate_count!=1:face=None
        return hs,face
def load_cal(path,identities,focus):
    if path is None:return None,[False,False]
    cal=Calibration.load(path)
    d=json.loads(path.with_suffix('.rig.json').read_text())
    if d.get('calibration_id')!=cal.id or d.get('identities')!=identities or d.get('focus')!=focus or d.get('size')!=[640,480] or not d.get('report',{}).get('accepted') or set(cal.by_id)!={'front','side'}:raise ValueError('calibration does not match this rig/focus')
    reflected=d.get("reflected",[False,False])
    if not isinstance(reflected,list) or len(reflected)!=2 or any(type(v) is not bool for v in reflected):raise ValueError("invalid camera reflection metadata")
    return cal,reflected
def label(im,lines):
    for i,line in enumerate(lines):
        cv2.putText(im,line,(8,19+18*i),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),3,cv2.LINE_AA)
        cv2.putText(im,line,(8,19+18*i),cv2.FONT_HERSHEY_SIMPLEX,.45,(245,245,245),1,cv2.LINE_AA)
def render(groups,face,skew,*,hand_status="WAITING",face_status="WAITING"):
    im=np.full((360,1280,3),26,np.uint8)
    for offset,axes,title in [(0,(0,1),'Front: X/Y (metres)'),(640,(0,2),'Top: X/Z (metres)')]:
        def pix(p):
            a,b=p[list(axes)]
            return int(offset+320+a*240),int(180-b*240 if axes[1]==1 else 30-b*240)
        cv2.rectangle(im,(offset,0),(offset+639,359),(90,90,90),1)
        for x in np.arange(-1.,1.01,.25):
            px=int(offset+320+x*240);cv2.line(im,(px,0),(px,359),(45,45,45),1)
        for j,(_,_,es) in enumerate(groups):
            coords={k:pix(v.position_m) for k,v in es.items()};color=(80,230,120) if j==0 else (225,130,90)
            if hand_status.startswith("HELD"):color=tuple(int(c*.55) for c in color)
            for a,b in EDGES:
                if str(a) in coords and str(b) in coords:cv2.line(im,coords[str(a)],coords[str(b)],color,2,cv2.LINE_AA)
            for p in coords.values():cv2.circle(im,p,3,color,-1)
        for v in face.values():cv2.circle(im,pix(v.position_m),5,(0,120,140) if face_status.startswith("HELD") else (0,220,255),-1)
        cv2.putText(im,title,(offset+8,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(230,230,230),1)
    cv2.putText(im,f'3D preview only | hands: {hand_status} | face: {face_status}',(8,348),cv2.FONT_HERSHEY_SIMPLEX,.48,(245,245,245),1,cv2.LINE_AA)
    return im
def main():
    from stereo_async import InferenceWorker
    from dataclasses import replace
    from stereo_capture import pair_times,pair_skew
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--calibration',type=Path);p.add_argument('--devices',nargs=2,metavar=('FRONT','SIDE'),help='two V4L device paths in calibration role order');p.add_argument('--focus',nargs=2,type=int,default=[0,0]);p.add_argument('--mode',choices=('head','hands','both'),default='hands')
    p.add_argument('--limit',type=int,default=0);p.add_argument('--seconds',type=float,default=0);p.add_argument('--no-window',action='store_true')
    p.add_argument('--full-search',action='store_true',help='use slower original exhaustive hand search');p.add_argument('--threads',type=int,choices=(1,2,3,4),default=2)
    p.add_argument('--backend',choices=('opencv','native'),default='opencv')
    a=p.parse_args()
    clock='driver' if a.backend=='native' else 'arrival'
    if a.no_window and a.limit<=0 and a.seconds<=0:p.error('headless requires finite limit or duration')
    ds=roles(a.devices);cal,reflected=load_cal(a.calibration,[n for d,n in ds],a.focus);mirror_preview=True
    cv2.setNumThreads(1)
    n=matched=expired=tight=0;skews=deque(maxlen=4096);driver_skews=deque(maxlen=4096);dur=deque(maxlen=4096);totals=deque(maxlen=4096);counts=[0,0];started=time.monotonic()
    insets=[DisplayHold(),DisplayHold()];hand_hold=DisplayHold();face_hold=DisplayHold();last_render=0.;rendered=0;rates=[0.,0.];last_counts=[0,0];last_rate=started;fusion_rate=0.;last_n=0
    # Resolve flip by role (never change calibration pixels for cosmetic mirror).
    def frame_for(f,j):
        return replace(f,image=cv2.flip(f.image,1)) if f is not None and reflected[j] else f
    try:
        with StereoCapture([d for d,nm in ds],focus=a.focus,backend=a.backend) as cap, InferenceWorker(a.mode,not a.full_search,a.threads,cal,clock=clock) as worker:
            while (not a.limit or n<a.limit) and (not a.seconds or time.monotonic()-started<a.seconds):
                now=time.monotonic()
                result=worker.poll()
                if result:
                    n+=1;dur.append(result.infer_s);totals.append(result.total_s)
                    ts=[f.arrival for f in result.pair];skews.append(abs(ts[0]-ts[1]))
                    timing=pair_times(result.pair,clock)
                    if timing is not None:
                        if clock=='driver':driver_skews.append(abs(timing[0]-timing[1]))
                        tight+=abs(timing[0]-timing[1])<=.030
                        ts=timing
                    stamp=min(ts)
                    if now-stamp<=.5:
                        matched+=bool(result.groups or result.face)
                        for j,(hs,hf) in enumerate(result.detections):
                            # Freeze the exact annotated image, not an overlay on
                            # unrelated live pixels. New results replace it atomically.
                            if hs or hf:
                                annot=result.pair[j].image.copy()
                                draw_hands(annot,{'current':hs,'delayed':[]})
                                if hf:
                                    for pt in hf['points'].values():cv2.circle(annot,tuple(np.asarray(pt).round().astype(int)),4,(0,220,255),-1)
                                inset=cv2.resize(annot,(240,160))
                                insets[j].update((inset,len(hs),bool(hf),abs(ts[0]-ts[1])),ts[j],now)
                            else:insets[j].update(None,ts[j],now,False)
                        hand_hold.update(result.groups,stamp,now,bool(result.groups))
                        face_hold.update(result.face,stamp,now,bool(result.face))
                    else:
                        expired+=1
                        for cache in (*insets,hand_hold,face_hold):cache.update(None,stamp,now,False)
                if worker.pending is None:
                    pair=cap.pair(timeout=0,max_age=.18,prefer_close=True,fallback_skew=.12,clock=clock)
                    if pair:worker.submit(tuple(frame_for(f,j) for j,f in enumerate(pair)))
                live=cap.latest();counts=cap.counts.copy()
                if now-last_rate>=1:
                    elapsed=now-last_rate;rates=[(x-y)/elapsed for x,y in zip(counts,last_counts)];fusion_rate=(n-last_n)/elapsed
                    last_rate=now;last_counts=counts.copy();last_n=n
                if now-started>8 and not any(live):raise RuntimeError('no camera frames')
                if not a.no_window and now-last_render>=1/30:
                    ims=[]
                    for j,f in enumerate(live):
                        f=frame_for(f,j)
                        im=f.image.copy() if f is not None else np.zeros((480,640,3),np.uint8)
                        if mirror_preview:im=cv2.flip(im,1)
                        age=now-f.arrival if f is not None else float('inf')
                        cached,status,stamp_age=insets[j].get(now)
                        # Permanent, fixed-size panel: no blink between camera
                        # pixels and an inset when inference briefly misses.
                        im[292:480,392:640]=24
                        if cached is not None:
                            inset,nh,hf,skew=cached
                            im[296:456,396:636]=cv2.flip(inset,1) if mirror_preview else inset
                            text=f'{status} {stamp_age*1000:.0f}ms | H{nh} F{int(hf)}'
                            color=(50,220,130) if status=='FRESH' else (80,180,240)
                            cv2.rectangle(im,(395,295),(636,456),color,1)
                        else:
                            text='Waiting for tracking' if status=='WAITING' else 'Tracking lost'
                            color=(170,170,170)
                            cv2.putText(im,'No current observation',(403,374),cv2.FONT_HERSHEY_SIMPLEX,.48,color,1,cv2.LINE_AA)
                        cv2.putText(im,text,(400,474),cv2.FONT_HERSHEY_SIMPLEX,.42,color,1,cv2.LINE_AA)
                        label(im,['Front' if j==0 else 'Side',f'Live {rates[j]:.1f} fps | inference {fusion_rate:.1f} Hz | age {max(0,age)*1000:.0f}ms','Driver SOE (provisional)' if clock=='driver' else 'Host-arrival pairing (provisional)'])
                        if age>.5:cv2.putText(im,'CAMERA STALE - NO FRESH FRAME',(8,110),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,255),2)
                        ims.append(im)
                    combined=np.hstack(ims)
                    if cal:
                        groups,hs,ha=hand_hold.get(now)
                        face,fs,fa=face_hold.get(now)
                        def status_age(status,age):return status if age is None else f'{status} {age*1000:.0f}ms'
                        combined=np.vstack((combined,render(groups or [],face or {},0.,hand_status=status_age(hs,ha),face_status=status_age(fs,fa))))
                    cv2.imshow('OpticalTrack Multi-camera',combined);rendered+=1;last_render=now
                if not a.no_window:
                    key=cv2.waitKey(1)&255
                    if key in (27,ord('q')):break
                    if key==ord('m'):mirror_preview=not mirror_preview
                time.sleep(.004)
            restarts=worker.restarts
    finally:cv2.destroyAllWindows()
    elapsed=time.monotonic()-started
    print(json.dumps({'pairs':n,'tight_pairs':tight,'loose_2d_pairs':n-tight,'capture_counts':counts,'capture_fps':[round(c/elapsed,2) for c in counts],'reconstructed_pairs':matched,'expired_results':expired,'worker_restarts':restarts,'rendered_frames':rendered,'median_arrival_skew_ms':1000*float(np.median(skews)) if skews else None,'backend':a.backend,'pair_clock':clock,'median_driver_skew_ms':1000*float(np.median(driver_skews)) if driver_skews else None,'median_inference_ms':1000*float(np.median(dur)) if dur else None,'median_total_ms':1000*float(np.median(totals)) if totals else None,'calibrated':bool(cal),'exposure_sync_verified':False,'elapsed_s':elapsed},indent=2),flush=True)
if __name__=='__main__':main()
