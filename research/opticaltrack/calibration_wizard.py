"""Guided offline calibration from surveyed room markers and known intrinsics.

Creates no calibration unless every camera passes independent validation.
The workflow is CLI-based; it never opens a physical camera.
"""
import argparse,json
from pathlib import Path
import numpy as np
from calibration import Calibration
from marker_calibration import marker_corners,fit_image
from vision import detect_markers

def template(path):
    # Placeholders are intentionally invalid until user supplies measurements.
    d={'schema':'opticaltrack.room-survey','version':1,'fit_ids':[0,1,2],'check_ids':[3,4,5],
       'markers':{str(i):{'center_m':None,'right':None,'up':None,'black_square_m':None} for i in range(6)},
       'cameras':[{'id':'cam0','image':'cam0.png','K':None,'distortion':None}]}
    with Path(path).open('x') as f:json.dump(d,f,indent=2)
    return d

def evaluate(path):
    import cv2
    path=Path(path).resolve(strict=True);d=json.loads(path.read_text())
    if d.get('schema')!='opticaltrack.room-survey' or d.get('version')!=1:raise ValueError('survey schema mismatch')
    fit_ids=d['fit_ids'];check_ids=d['check_ids']
    if not all(type(i) is int and 0<=i<50 for i in fit_ids+check_ids):raise ValueError('invalid marker IDs')
    world={}
    for i in fit_ids+check_ids:
        m=d['markers'][str(i)]
        if any(m.get(k) is None for k in ('center_m','right','up','black_square_m')):
            raise ValueError(f'marker {i}: measured center, axes and black square size required')
        world[i]=marker_corners(m['center_m'],m['right'],m['up'],m['black_square_m'])
    cams=d['cameras']
    ids=[c['id'] for c in cams]
    if not 1<=len(ids)<=32 or len(set(ids))!=len(ids):raise ValueError('invalid camera list')
    results=[];valid=[]
    for c in cams:
        cid=c['id']
        if c.get('K') is None or c.get('distortion') is None:raise ValueError(f'{cid}: known intrinsics and distortion required')
        image_path=(path.parent/c['image']).resolve(strict=True)
        if not image_path.is_file():raise ValueError('local image required')
        img=cv2.imread(str(image_path))
        if img is None:raise ValueError(f'{cid}: unreadable calibration image')
        rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB);found=sorted(detect_markers(rgb))
        missing=sorted(set(fit_ids+check_ids)-set(found))
        fit=None if missing else fit_image(rgb,cid,np.asarray(c['K']),tuple(c['distortion']),world,fit_ids,check_ids)
        row={'camera':cid,'detected_ids':found,'missing_ids':missing,'accepted':fit is not None}
        if fit:
            valid.append(fit.calibration)
            row.update(fit_inliers=fit.fit_inliers,fit_rms_px=fit.fit_rms_px,
                       validation_rms_px=fit.validation_rms_px,validation_max_px=fit.validation_max_px)
        else:row['action']='Make all targets visible and verify measured corners, intrinsics and noncoplanar placement.'
        results.append(row)
    cal=Calibration(valid) if len(valid)==len(cams) else None
    return cal,{'accepted':cal is not None,'calibration_id':cal.id if cal else None,'cameras':results,
                'note':'Holdout reprojection validation; physical survey accuracy is not independently established.'}

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('template');q.add_argument('path')
    q=sub.add_parser('fit');q.add_argument('survey');q.add_argument('--output',required=True);q.add_argument('--report',required=True)
    a=p.parse_args()
    if a.cmd=='template':
        template(a.path)
        print('1. Print room-targets-a4.svg at actual size.\n2. Measure each marker black square, center and upright axes.\n3. Mount fit and check markers at different depths.\n4. Add calibrated intrinsics and a local image for each camera to the survey JSON.\n5. Run fit; inspect holdout results.')
    else:
        if Path(a.output).exists() or Path(a.report).exists():p.error('choose new output and report paths')
        cal,report=evaluate(a.survey)
        with Path(a.report).open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
        if cal:cal.save(a.output)
        print(json.dumps(report,indent=2))
        if not cal:raise SystemExit(1)
if __name__=='__main__':main()
