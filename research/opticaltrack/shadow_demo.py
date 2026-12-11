"""Loopback-only synthetic metric observation transport smoke test."""
import argparse,json,socket,time
from calibration import Calibration
from pipeline import PipelineFrame
from replay import read_recording
from external_tracking import encode,ShadowReceiver,send_local

def run(calibration,recording,limit=90):
    cal=Calibration.load(calibration)
    rx=ShadowReceiver('offline-demo',cal.id,allow_synthetic=True)
    total=0; joints=0; size=[]; times=[]
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as a,socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as b:
        a.bind(('127.0.0.1',0)); a.settimeout(1.)
        origin=None
        for i,(t,e) in enumerate(read_recording(recording,calibration_id=cal.id)):
            if i>=limit: break
            # One synthetic epoch for the complete replay. Delay delivery
            # beyond the largest possible within-group exposure offset.
            if origin is None: origin=time.monotonic()-t-.015
            time.sleep(max(0.,origin+t+.015-time.monotonic()))
            packet=encode(PipelineFrame(t,(),e,{}),session_id='offline-demo',calibration_id=cal.id,
                sequence=i,clock_origin_s=origin,synthetic=True)
            tick=time.perf_counter_ns()
            send_local(b,a.getsockname()[1],packet)
            data,_=a.recvfrom(32769); d=rx.accept(data,time.monotonic())
            times.append((time.perf_counter_ns()-tick)/1e6)
            total+=1; joints+=len(d['joints']); size.append(len(packet))
    return {'packets':total,'joints':joints,'max_packet_bytes':max(size),
            'max_loopback_ms':max(times),'synthetic':True,'driver_connected':False}
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('calibration'); p.add_argument('recording')
    a=p.parse_args(); print(json.dumps(run(a.calibration,a.recording),indent=2))
