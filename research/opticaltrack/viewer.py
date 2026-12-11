"""Export an offline, self-contained interactive skeleton replay viewer."""
import argparse
import json
from pathlib import Path
from adapter_experiment import observation_session
from replay import read_recording
from temporal import TemporalTracker
from skeleton_prior import EDGES

def build(frames,path):
    tracker=TemporalTracker(); rows=[]
    for t,es in frames:
        tracked=tracker.update(t,es)
        rows.append({'t':t,'joints':{n:{'p':o.position_m.tolist(),'kind':o.kind}
                      for n,o in tracked.items() if o is not None}})
        if len(rows)>18000: raise ValueError('viewer supports at most 18000 frames')
    if not rows: raise ValueError('empty replay')
    payload=json.dumps({'frames':rows,'edges':EDGES},allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    template=Path(__file__).with_name('viewer-template.html').read_text()
    if template.count('<!--PAYLOAD-->')!=1: raise ValueError('bad viewer template')
    Path(path).write_text(template.replace('<!--PAYLOAD-->',payload),encoding='utf-8')
    return len(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--recording'); p.add_argument('--calibration-id')
    p.add_argument('--output',default='.local-models/skeleton-demo.html'); a=p.parse_args()
    if a.recording and not a.calibration_id: p.error('recording requires calibration ID')
    frames=read_recording(a.recording,calibration_id=a.calibration_id) if a.recording else (
        (t,e) for t,_,e in observation_session(881,3,(0,),frames=180,burst=True))
    print(f'Exported {build(frames,a.output)} frames to {a.output}')
