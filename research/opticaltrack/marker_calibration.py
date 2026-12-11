"""Printable ArUco targets and calibrated room-marker pose estimation.

Corner ordering is marker-local top-left, top-right, bottom-right, bottom-left
when viewed upright. Measure the black square, not its white quiet zone.
Known world coordinates must be surveyed; a marker ID alone is not a pose.
"""
from pathlib import Path
import numpy as np
from vision import detect_markers
from room_calibration import estimate_extrinsics

def marker_corners(center,right,up,size_m):
    c,x,y=(np.asarray(a,float) for a in (center,right,up))
    if (any(a.shape!=(3,) for a in (c,x,y)) or not np.isfinite([*c,*x,*y,size_m]).all()
        or size_m<=0 or not np.isclose(np.linalg.norm(x),1.,atol=1e-6)
        or not np.isclose(np.linalg.norm(y),1.,atol=1e-6) or abs(x@y)>1e-6):
        raise ValueError('invalid measured marker axes or size')
    return np.array([c+size_m/2*(sx*x+sy*y) for sx,sy in ((-1,1),(1,1),(1,-1),(-1,-1))])

def fit_image(rgb,camera_id,K,distortion,world_markers,fit_ids,check_ids):
    fit_ids,check_ids=tuple(fit_ids),tuple(check_ids)
    if (len(set(fit_ids))!=len(fit_ids) or len(set(check_ids))!=len(check_ids) or
        set(fit_ids)&set(check_ids) or min(len(fit_ids),len(check_ids))<2):
        raise ValueError('need distinct fit and holdout markers')
    for i in fit_ids+check_ids:
        a=np.asarray(world_markers[i],float)
        if a.shape!=(4,3) or not np.isfinite(a).all(): raise ValueError('invalid world corners')
    detected=detect_markers(rgb)
    if any(i not in detected for i in fit_ids+check_ids): return None
    h,w=rgb.shape[:2]
    return estimate_extrinsics(camera_id,K,distortion,w,h,
        np.concatenate([world_markers[i] for i in fit_ids]),
        np.concatenate([detected[i] for i in fit_ids]),
        np.concatenate([world_markers[i] for i in check_ids]),
        np.concatenate([detected[i] for i in check_ids]))

def print_sheet(path):
    """Vector A4 sheet with six 70 mm markers and 100 mm scale reference."""
    import cv2
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">',
         '<rect width="210" height="297" fill="white"/>',
         '<g fill="black" font-family="sans-serif" font-size="3.5">',
         '<text x="15" y="10" font-size="4.5">OpticalTrack room targets | DICT_4X4_50</text>',
         '<text x="15" y="16">Print at 100% / actual size. Verify the 100 mm line and black square.</text>']
    for i in range(6):
        x=20+(i%2)*100; y=23+(i//2)*81
        marker=cv2.aruco.generateImageMarker(dictionary,i,6)
        out.append(f'<g transform="translate({x} {y})">')
        for row,col in zip(*np.where(marker==0)):
            out.append(f'<rect x="{col*70/6:.9f}" y="{row*70/6:.9f}" width="{70/6:.9f}" height="{70/6:.9f}"/>')
        out.append(f'<text x="35" y="75" text-anchor="middle">ID {i} | 70 mm | {"FIT" if i<3 else "CHECK"}</text></g>')
    out+=['<path d="M20 274V280 M20 277H120 M120 274V280" stroke="black" stroke-width=".35" fill="none"/>',
          '<text x="70" y="273" text-anchor="middle">100 mm</text>',
          '<text x="15" y="289">Mount on different depths; retain white margins and record upright axes.</text>',
          '</g></svg>']
    with Path(path).open('x',encoding='utf-8') as f: f.write('\n'.join(out)+'\n')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--print-sheet',required=True)
    a=p.parse_args(); print_sheet(a.print_sheet)
