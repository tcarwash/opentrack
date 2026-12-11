"""Offline rendered multiview target demo, not a human pose benchmark.

Each synthetic body joint is a uniquely colored image target. Color centroid
detection runs on actual images; this tests capture-independent integration,
clock mapping, triangulation and recording, not neural detection accuracy.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from biomechanics import articulated_pose
from simulate import rig
from calibration import CalibratedCamera,Calibration
from synchronization import ClockMap,fit_clock
from pipeline import Pipeline,Landmark
from replay import write_recording,read_recording
from viewer import build

def palette(names):
    # 27 separated colors, excluding near-black background.
    values=[64,144,224]
    colors=[(r,g,b) for r in values for g in values for b in values]
    return dict(zip(names,colors))

def render(camera,truth,colors,rng,dropout):
    import cv2
    image=np.zeros((camera.height,camera.width,3),np.uint8)
    for n,p in truth.items():
        if rng.random()<dropout: continue
        uv,_=camera.camera.project(p)
        x,y=np.rint(uv).astype(int)
        if 5<=x<camera.width-5 and 5<=y<camera.height-5:
            cv2.circle(image,(x,y),4,colors[n],-1)
    return image

def detect(image,colors):
    import cv2
    result={}
    for n,color in colors.items():
        mask=cv2.inRange(image,np.array(color,np.uint8),np.array(color,np.uint8))
        m=cv2.moments(mask,binaryImage=True)
        if m['m00']>=12:
            result[n]=Landmark((m['m10']/m['m00'],m['m01']/m['m00']))
    return result

def run(frames,outdir):
    import cv2
    cv2.setNumThreads(2)
    outdir=Path(outdir); outdir.mkdir(parents=True,exist_ok=False)
    cal=Calibration([CalibratedCamera(c,640,480) for c in rig(4)])
    cal.save(outdir/'calibration.json')
    # Independent ideal timing anchors to fit known synthetic clock offsets/drift.
    clocks={}
    true_maps={}
    for i,c in enumerate(cal.cameras):
        scale=1+i*25e-6; offset=i*.021
        local=np.linspace(0,10,8); ref=scale*local+offset
        true_maps[c.camera.camera_id]=(scale,offset)
        clocks[c.camera.camera_id]=fit_clock(local,ref,max_residual_s=.001)
    pipeline=Pipeline(cal,'cam0')
    colors=palette(articulated_pose(0).keys())
    rng=np.random.default_rng(90210)
    samples=[]; errors=[]; predictions=[]; groups={}; times=[]; missing=0
    for i in range(frames):
        t=i/30
        truth=articulated_pose(t,family='reach')
        tick=time.perf_counter_ns()
        for j,c in enumerate(cal.cameras):
            cid=c.camera.camera_id
            skew=j*.001 if i%17 else j*.006
            actual=t+skew
            scale,offset=true_maps[cid]
            local=(actual-offset)/scale
            mapped=clocks[cid].convert(local)
            image=render(c,articulated_pose(actual,family='reach'),colors,rng,.07)
            if i==0: cv2.imwrite(str(outdir/(cid+'.png')),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
            pipeline.push(cid,i,mapped,detect(image,colors),uncertainty_s=clocks[cid].uncertainty_s,
                          timestamp_kind='synthetic_exposure')
        result=pipeline.step(); samples.append((t,result.observations))
        times.append((time.perf_counter_ns()-tick)/1e6)
        groups[len(result.cameras)]=groups.get(len(result.cameras),0)+1
        for n,p in truth.items():
            e=result.observations.get(n)
            if e is None: missing+=1
            else: errors.append(np.linalg.norm(e.position_m-p))
            o=result.tracks.get(n)
            if o is not None and o.kind=='prediction': predictions.append(np.linalg.norm(o.position_m-p))
    write_recording(outdir/'session.jsonl',samples,calibration_id=cal.id)
    count=build(read_recording(outdir/'session.jsonl',calibration_id=cal.id),outdir/'viewer.html')
    report={'frames':frames,'replay_frames':count,'calibration_id':cal.id,'matched_camera_counts':groups,
            'metric_coverage':len(errors)/(frames*len(colors)),
            'metric_p95_cm':float(np.percentile(errors,95)*100),
            'metric_max_cm':float(max(errors)*100),
            'prediction_count':len(predictions),'processing_median_ms':float(np.median(times)),
            'note':'rendered colored joint targets, ideal clock anchors, synthetic rig; no live camera or neural detection'}
    (outdir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--frames',type=int,default=90); p.add_argument('--output',required=True)
    a=p.parse_args()
    if not 2<=a.frames<=600: p.error('frames must be 2–600')
    print(json.dumps(run(a.frames,a.output),indent=2))
