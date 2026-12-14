"""Stable webcam selection for standalone interactive modes.

Resolve Linux V4L by-id links on each launch; never probe/open headset sensors.
Explicit /dev/videoN selection remains supported.
"""
from pathlib import Path
import re

VIDEO=re.compile(r'^/dev/video[0-9]+$')

def candidates(root=Path('/dev/v4l/by-id')):
    result={}
    for p in sorted(root.glob('*-video-index0')):
        if any(x in p.name.lower() for x in ('rift_s_sensor','oculus','headset')):continue
        try:target=p.resolve(strict=True)
        except OSError:continue
        if VIDEO.fullmatch(str(target)):result[str(target)]=p.name
    return result

def select_camera(device=None):
    if device is not None and device!='auto':
        p=Path(device)
        if not VIDEO.fullmatch(device):
            if not str(p).startswith('/dev/v4l/by-id/'):raise ValueError('use /dev/videoN, /dev/v4l/by-id/... or auto')
            p=p.resolve(strict=True)
        if not VIDEO.fullmatch(str(p)):raise ValueError('not a V4L video device')
        return str(p)
    found=candidates()
    if len(found)==1:return next(iter(found))
    if found:raise ValueError('multiple webcams: choose --device from '+', '.join(f'{d} ({n})' for d,n in found.items()))
    raise ValueError('no unambiguous webcam found; specify --device /dev/videoN')

def is_lifecam(device):
    return 'lifecam_hd-6000' in candidates().get(device,'').lower()
