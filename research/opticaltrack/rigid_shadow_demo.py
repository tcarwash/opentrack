"""End-to-end synthetic rendered pose -> local shadow datagram -> receiver."""
import hashlib,json,socket,time
from pathlib import Path
import numpy as np
from rigid_tracking import RigidEstimate
from spatial_preview import RigidDemo
from rigid_wire import encode,Receiver
from external_tracking import send_local

def run():
    source=RigidDemo(36)
    model_id=hashlib.sha256(json.dumps({str(k):v.tolist() for k,v in source.model.items()},sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ids=dict(session_id='synthetic-shadow',calibration_id=source.cal.id,model_id=model_id,object_id='fixture')
    receiver=Receiver(**ids,allow_synthetic=True)
    # Pace a fixed synthetic session epoch. Rendering is outside transport timing.
    frames=list(source)
    origin=time.monotonic()+.02
    accepted=0;missing=0;times=[];sizes=[]
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as rx,socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as tx:
        rx.bind(('127.0.0.1',0));rx.settimeout(1.)
        for frame in frames:
            t=frame['capture_s'];time.sleep(max(0.,origin+t-time.monotonic()))
            pose=frame['rigid_poses'].get('fixture')
            if not pose:missing+=1;continue
            e=RigidEstimate(np.array(pose['p']),np.array(pose['R']),t,tuple(pose['cameras']),pose['rms_px'])
            packet=encode(e,**ids,sequence=frame['sequence'],clock_origin_s=origin,synthetic=True)
            tick=time.perf_counter()
            send_local(tx,rx.getsockname()[1],packet)
            data,_=rx.recvfrom(32768);decoded=receiver.accept(data,time.monotonic())
            times.append((time.perf_counter()-tick)*1000);sizes.append(len(packet))
            np.testing.assert_allclose(decoded['position_m'],e.position_m)
            accepted+=1
    assert accepted+missing==36 and accepted>0
    return {'frames':36,'accepted':accepted,'unavailable':missing,'max_datagram_bytes':max(sizes),
            'transport_p95_ms':float(np.percentile(times,95)),'synthetic':True,'vr_connected':False}
if __name__=='__main__':
    r=run();Path('rigid-shadow-baseline.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
