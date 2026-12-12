"""Explicit temporary manual focus for a selected V4L2 camera."""
import re
import subprocess

AUTO='focus_automatic_continuous'
ABS='focus_absolute'

class FocusLock:
    def __init__(self,device,value,*,run=subprocess.run):
        if not re.fullmatch(r'/dev/video[0-9]+',device) or type(value) is not int:raise ValueError('invalid focus settings')
        self.device=device;self.value=value;self.run=run;self.original=None
    def ctl(self,*args):
        return self.run(['v4l2-ctl','-d',self.device,*args],check=True,capture_output=True,text=True,timeout=3).stdout
    def read(self):
        s=self.ctl('--get-ctrl='+AUTO+','+ABS)
        values={k:int(v) for k,v in re.findall(r'(\w+):\s*(-?\d+)',s)}
        return values[AUTO],values[ABS]
    def start(self):
        s=self.ctl('--list-ctrls')
        line=next((l for l in s.splitlines() if l.strip().startswith(ABS+' ')),None)
        if not line or AUTO not in s:raise ValueError('manual focus unsupported by camera')
        m=re.search(r'min=(-?\d+) max=(-?\d+) step=(\d+)',line)
        if not m:raise ValueError('unknown focus range')
        lo,hi,step=map(int,m.groups())
        if not lo<=self.value<=hi or step<1 or (self.value-lo)%step:raise ValueError(f'focus must be {lo}–{hi}, step {step}')
        self.original=self.read()
        try:
            self.ctl('--set-ctrl='+AUTO+'=0')
            self.ctl('--set-ctrl='+ABS+'='+str(self.value))
            if self.read()!=(0,self.value):raise RuntimeError('focus readback mismatch')
        except Exception:
            self.close();raise
    def close(self):
        if self.original is None:return
        auto,value=self.original
        try:
            # Restore the previous manual setting only when it was active.
            if auto==0:self.ctl('--set-ctrl='+ABS+'='+str(value))
        finally:
            self.ctl('--set-ctrl='+AUTO+'='+str(auto))
            self.original=None

class SharpnessMonitor:
    """Relative sharpness of a fixed central image crop; not proof of defocus."""
    def __init__(self):
        from collections import deque
        self.history=deque(maxlen=90)
    def update(self,rgb):
        import cv2
        import numpy as np
        h,w=rgb.shape[:2]
        g=cv2.cvtColor(rgb[h//4:3*h//4,w//4:3*w//4],cv2.COLOR_RGB2GRAY)
        g=cv2.resize(g,(160,120),interpolation=cv2.INTER_AREA)
        score=float(cv2.Laplacian(g,cv2.CV_32F).var())
        baseline=float(np.percentile(self.history,75)) if len(self.history)>=15 else None
        ratio=score/baseline if baseline is not None and baseline>=5 else None
        drop=ratio is not None and ratio<.4
        self.history.append(score)
        return {'sharpness':score,'relative_sharpness':ratio,'sharpness_drop':drop,'center_brightness':float(g.mean())}
