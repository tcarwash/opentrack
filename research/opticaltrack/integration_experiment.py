"""Offline app integration acceptance checks (no physical camera or VR)."""
import json,re,time,tempfile,threading,urllib.request,urllib.error
from pathlib import Path
import numpy as np
import cv2
from preview import Publisher,SyntheticSource,server_for
from diagnostic_recording import DiagnosticRecorder
from video_preview import VideoSource
from adaptive_verification_experiment import seq

def run():
    cv2.setNumThreads(2)
    report={}
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        # Verify actual browser-facing endpoint and controlled recording lifecycle.
        rec=DiagnosticRecorder(root,max_frames=80)
        pub=Publisher(SyntheticSource(4,anatomy=True),recorder=rec)
        server=server_for(pub);thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start();pub.thread.start()
        url='http://127.0.0.1:'+str(server.server_port)
        def get(path):
            with urllib.request.urlopen(url+path,timeout=3) as r:return r.read()
        def post(path,token):
            req=urllib.request.Request(url+path,data=b'',headers={'Origin':url,'X-OpticalTrack-Token':token},method='POST')
            with urllib.request.urlopen(req,timeout=3) as r:return json.load(r)
        try:
            token=re.search(r"const recordingToken='([^']+)'",get('/').decode()).group(1)
            rejected=False
            try:post('/record-start','wrong-token')
            except urllib.error.HTTPError as e:rejected=e.code==403
            assert rejected
            status=post('/record-start',token)
            end=time.monotonic()+25
            while time.monotonic()<end:
                row=json.loads(get('/snapshot'))
                if row.get('status')=='error':raise RuntimeError(row)
                if row.get('anatomy',{}).get('state')=='ready' and row.get('constrained'):break
                time.sleep(.1)
            assert row['constrained'] and row['observations']
            final=post('/record-stop',token)
            lines=[json.loads(s) for s in (root/status['file']).read_text().splitlines()]
            assert len(lines)==final['frames']+1 and final['frames']>0
            assert all('jpeg' not in c for r in lines[1:] for c in r['cameras'])
            assert all(v['kind']=='constrained' for v in row['constrained'].values())
            assert all(v['kind']=='triangulated' for v in row['observations'].values())
            report['standalone']={'recorded_frames':final['frames'],'unauthorized_control_rejected':rejected,
                'raw_images_recorded':False,'anatomy_segments':row['anatomy']['segments'],
                'raw_joints':len(row['observations']),'constrained_joints':len(row['constrained'])}
        finally:
            server.shutdown();server.server_close();pub.close();thread.join(3)
        image=cv2.resize(cv2.cvtColor(cv2.imread('.local-models/zoo/pose.jpg'),cv2.COLOR_BGR2RGB),(640,426))
        clip=root/'person.avi';w=cv2.VideoWriter(str(clip),cv2.VideoWriter_fourcc(*'MJPG'),30,(640,426))
        if not w.isOpened():raise RuntimeError('video encoder unavailable')
        for a,m in seq(image,'smooth',n=12):w.write(cv2.cvtColor(a,cv2.COLOR_RGB2BGR))
        w.release()
        rows=list(VideoSource(clip,limit=12))
        counts=[len(r['relative_body']) for r in rows]
        assert max(counts)>0
        assert all(not r['observations'] and not r['tracks'] and r['calibration_id'] is None for r in rows)
        assert all(not r['relative_body'] or r['image_track']['kind']=='detector' for r in rows)
        report['monocular']={'frames':len(rows),'fresh_inferred_pose_frames':sum(n>0 for n in counts),
            'max_inferred_landmarks':max(counts),'metric_observations':0,
            'note':'real neural backend on encoded transformed photograph; no absolute accuracy claim'}
    return report
if __name__=='__main__':
    r=run();Path('integration-baseline.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
