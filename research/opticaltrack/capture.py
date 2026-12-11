"""Bounded FFmpeg RGB frame smoke test; no camera opened unless explicitly selected.

Timestamps are host arrival timestamps, NOT sensor exposure timestamps.
Do not use this adapter for precise multi-camera synchronization yet.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np


def capture_frames(*, width=640,height=480,fps=30,count=30,device=None,timeout=15.):
    if not (1<=width<=4096 and 1<=height<=2160 and 1<=fps<=120 and 1<=count<=300 and timeout>0):
        raise ValueError('invalid capture limits')
    args=['ffmpeg','-nostdin','-hide_banner','-loglevel','error']
    if device is None:
        args+=['-f','lavfi','-i',f'testsrc=size={width}x{height}:rate={fps}']
    else:
        path=Path(device)
        if not path.is_absolute() or not path.resolve().is_relative_to('/dev'):
            raise ValueError('expected explicit device path under /dev')
        args+=['-f','v4l2','-framerate',str(fps),'-video_size',f'{width}x{height}','-i',str(path)]
    args+=['-frames:v',str(count),'-an','-vf',f'scale={width}:{height}',
           '-pix_fmt','rgb24','-threads','1','-f','rawvideo','pipe:1']
    import selectors
    import os
    with tempfile.TemporaryFile() as err:
        p=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=err)
        deadline=time.monotonic()+timeout
        frame_bytes=width*height*3
        try:
            with selectors.DefaultSelector() as sel:
                sel.register(p.stdout,selectors.EVENT_READ)
                buf=bytearray()
                for i in range(count):
                    while len(buf)<frame_bytes:
                        remaining=deadline-time.monotonic()
                        if remaining<=0 or not sel.select(remaining):
                            raise TimeoutError('capture timed out')
                        chunk=os.read(p.stdout.fileno(),min(65536,frame_bytes-len(buf)))
                        if not chunk:
                            err.seek(0)
                            raise RuntimeError('incomplete RGB frame: '+err.read(4096).decode(errors='replace'))
                        buf.extend(chunk)
                    yield {'sequence':i,'arrival_monotonic_ns':time.monotonic_ns(),
                           'timestamp_kind':'host_arrival','rgb':np.frombuffer(bytes(buf),dtype=np.uint8).reshape(height,width,3)}
                    buf.clear()
            if p.wait(timeout=max(.01,deadline-time.monotonic())):
                err.seek(0)
                raise RuntimeError(err.read(4096).decode(errors='replace'))
        finally:
            if p.poll() is None:
                p.terminate()
                try: p.wait(timeout=2)
                except subprocess.TimeoutExpired: p.kill(); p.wait()
            p.stdout.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',help='explicit Linux /dev/videoN; default synthetic source')
    parser.add_argument('--frames',type=int,default=30)
    parser.add_argument('--width',type=int,default=640)
    parser.add_argument('--height',type=int,default=480)
    parser.add_argument('--fps',type=int,default=30)
    a=parser.parse_args()
    frames=0; first=None; last=None; changed=0; previous=None
    for frame in capture_frames(width=a.width,height=a.height,fps=a.fps,count=a.frames,device=a.device):
        if first is None: first=frame['arrival_monotonic_ns']
        last=frame['arrival_monotonic_ns']; frames+=1
        if previous is not None and np.any(previous!=frame['rgb']): changed+=1
        previous=frame['rgb']
    print(json.dumps({'source':a.device or 'synthetic_ffmpeg','frames':frames,'changed_frames':changed,
                      'shape':[a.height,a.width,3],'timestamp_kind':'host_arrival',
                      'arrival_span_s':(last-first)/1e9},indent=2))

if __name__=='__main__': main()
