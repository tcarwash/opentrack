"""Opt-in loopback adapter to OpenTrack's existing UDP tracker.

Reads only the local preview. Translation is disabled unless the user
supplies a neutral distance. No metric-world or VR fusion claim.
Legacy UDP has no validity bit: on loss, stop sending and warn.
"""
import argparse,json,math,socket,struct,time,urllib.request
import numpy as np
from head_motion import rotation
from head_translation import relative_position

class Bridge:
    def __init__(self,*,distance_cm=None,layer='filtered'):
        if layer not in ('raw','filtered','predicted','adaptive'):raise ValueError('invalid layer')
        if distance_cm is not None and (not math.isfinite(distance_cm) or not 20<=distance_cm<=300):raise ValueError('neutral distance outside 20–300 cm')
        self.distance=distance_cm;self.layer=layer;self.neutral=None;self.position=None;self.epoch=None;self.seq=-1;self.reason='waiting_for_neutral';self.invalidated=False
    def update(self,row,now):
        if self.invalidated:return None
        if row.get('status')!='running' or row.get('mode')!='webcam' or row.get('image_track',{}).get('mode')!='head':
            self.reason='not_live_head_source';return None
        stamp=row.get('published_monotonic_s',-1)
        if not isinstance(stamp,(int,float)) or not 0<=now-stamp<=.2:
            self.reason='stale';return None
        seq=row.get('sequence')
        if type(seq) is not int:return None
        if seq<self.seq:
            self.reason='source_restarted';self.invalidated=True;return None
        if seq==self.seq:return None
        self.seq=seq
        epoch=row['image_track'].get('head_target_epoch')
        if self.neutral is not None and epoch!=self.epoch:
            self.reason='target_changed';self.invalidated=True;return None
        cams=row.get('cameras',[])
        if len(cams)!=1:return None
        m=cams[0].get('head_motion');p=cams[0].get('head_translation')
        if not m or (self.distance is not None and not p):
            self.reason='tracking_unavailable';return None
        r=rotation(m[self.layer]['R'])
        pos=np.asarray(p['raw' if self.layer=='raw' else 'filtered'],float) if p else None
        if self.neutral is None:
            self.neutral=rotation(m['filtered']['R']);self.position=np.asarray(p['filtered'],float) if p else None;self.epoch=epoch
        rr=self.neutral.inv()*r
        # Match the native neural tracker convention: optical x right,
        # y down, z away -> tracker internal x forward, y up, z left.
        B=np.array([[0.,0.,-1.],[0.,-1.,0.],[-1.,0.,0.]])
        R=B@rr.as_matrix()@B.T
        yaw=math.degrees(math.atan2(R[2,0],R[0,0]))
        pitch=math.degrees(math.atan2(R[1,0],math.hypot(R[2,0],R[0,0])))
        roll=-math.degrees(math.atan2(-R[1,2],R[1,1]))
        xyz=np.zeros(3) if self.distance is None else relative_position(pos,self.position)*self.distance*np.array([1.,-1.,1.])
        values=(*xyz,yaw,pitch,roll)
        if not np.isfinite(values).all() or max(map(abs,xyz))>100 or max(map(abs,(yaw,pitch,roll)))>100:
            self.reason='outside_bounds';return None
        self.reason='tracking'
        return struct.pack('<6d',*values)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preview-port',type=int,default=8769)
    p.add_argument('--udp-port',type=int,default=4242)
    p.add_argument('--neutral-distance-cm',type=float)
    p.add_argument('--layer',choices=('raw','filtered','predicted','adaptive'),default='filtered')
    p.add_argument('--send',action='store_true',help='explicitly enable loopback UDP output; default prints only')
    a=p.parse_args()
    if not 1<=a.preview_port<=65535 or not 1<=a.udp_port<=65535:p.error('invalid port')
    b=Bridge(distance_cm=a.neutral_distance_cm,layer=a.layer)
    last=None;last_report=0.
    print('Look straight ahead before starting. Ctrl+C stops. Legacy receiver holds last pose on loss; stop OpenTrack if tracking is lost.',flush=True)
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
        try:
            while True:
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{a.preview_port}/snapshot',timeout=.3) as response:
                        row=json.load(response)
                    packet=b.update(row,time.monotonic())
                except (OSError,ValueError,KeyError,TypeError):
                    packet=None;b.reason='preview_unavailable_or_invalid'
                if packet and a.send:s.sendto(packet,('127.0.0.1',a.udp_port))
                now=time.monotonic()
                if b.reason!=last or now-last_report>=1:
                    print(b.reason,tuple(round(v,2) for v in struct.unpack('<6d',packet)) if packet else '',flush=True);last=b.reason;last_report=now
                if b.invalidated:break
                time.sleep(.025)
        except KeyboardInterrupt:pass
if __name__=='__main__':main()
