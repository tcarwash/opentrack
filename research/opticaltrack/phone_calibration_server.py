"""Local phone calibration target server; no video, arbitrary file serving or uploads."""
import argparse,json,math,os,tempfile,time,uuid,re
from urllib.parse import urlsplit,parse_qs
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import cv2,numpy as np
from stereo_calibrate import board

ROOT=Path(__file__).resolve().parent/'phone_calibration'
STATE=Path.home()/'.cache/opticaltrack/phone-target.json'
PROGRESS=STATE.with_name('phone-progress.json')
PATTERNS={'phone':(5,3),'sequence':(5,3),'standard':(7,5),'checker':(10,7),'marker':(1,1)}
def images():
    result={}
    for name,(cols,rows) in PATTERNS.items():
        if name=='sequence':
            for v in range(3):
                im=board(phone=True,variant=v).generateImage((cols*200,rows*200),marginSize=0)
                ok,b=cv2.imencode('.png',im)
                if not ok:raise RuntimeError('PNG encoding failed')
                result[f'/target/sequence-{v}.png']=('image/png',b.tobytes())
            continue
        if name in ('phone','standard'):
            im=board(phone=name=='phone').generateImage((cols*200,rows*200),marginSize=0)
        elif name=='checker':
            im=np.zeros((rows*120,cols*120),np.uint8)
            for y in range(rows):
                for x in range(cols):
                    im[y*120:(y+1)*120,x*120:(x+1)*120]=255*((x+y)%2)
        else:im=cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),10,800)
        ok,b=cv2.imencode('.png',im)
        if not ok:raise RuntimeError('PNG encoding failed')
        result['/target/'+name+'.png']=('image/png',b.tobytes())
    return result
def target_payload(d):
    if not isinstance(d,dict) or set(d)!={'target','board_width_mm','css_width','source'}:raise ValueError('invalid target')
    name=d['target']
    if name not in ('phone','standard','sequence') or d['source'] not in ('card','ruler'):raise ValueError('measured ChArUco scale required')
    w,px=d['board_width_mm'],d['css_width'];cols,rows=PATTERNS[name]
    if type(w) not in (float,int) or type(px) is not int or not math.isfinite(w) or not 5<=w/cols<=150 or not 30<=px<=10000 or not .05<=w/px<=1.5:raise ValueError('invalid scale')
    return {'version':1,'target':name,'board_size':[cols,rows],'board_width_mm':w,'square_mm':w/cols,'source':d['source'],'css_width':px,'saved_unix_s':time.time(),'session_id':uuid.uuid4().hex}
def save_state(path,d):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.phone-target-')
    try:
        with os.fdopen(fd,'w') as f:json.dump(d,f,indent=2,allow_nan=False)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
def make_server(bind,port,state=STATE,progress=PROGRESS):
    assets={'/':('text/html; charset=utf-8',(ROOT/'index.html').read_bytes()),'/style.css':('text/css',(ROOT/'style.css').read_bytes()),'/app.js':('text/javascript',(ROOT/'app.js').read_bytes()),**images()}
    # Render the marker matrix locally; browser draws preloaded IDs without
    # network requests or reference to browser clock values.
    from stereo_timing import STATES
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    cells=[(cv2.aruco.generateImageMarker(dictionary,i,6)>127).astype(int).tolist() for i in range(STATES)]
    assets.update({'/timing':('text/html; charset=utf-8',(ROOT/'timing.html').read_bytes()),
                   '/timing.js':('text/javascript',(ROOT/'timing.js').read_bytes()),
                   '/timing-markers.json':('application/json',json.dumps(cells).encode())})
    class Handler(BaseHTTPRequestHandler):
        def respond(self,code,content_type,data):
            self.send_response(code);self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff');self.send_header('Referrer-Policy','no-referrer')
            self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; img-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers();self.wfile.write(data)
        def do_GET(self):
            url=urlsplit(self.path)
            if url.path=='/api/progress':
                session=parse_qs(url.query).get('session',[''])[0]
                if not re.fullmatch(r'[0-9a-f]{32}',session):self.respond(400,'text/plain',b'Invalid session');return
                try:
                    if progress.stat().st_size>4096:raise ValueError('invalid progress')
                    d=json.loads(progress.read_text())
                    if d.get('session_id')!=session or d.get('version')!=1:raise ValueError('different session')
                    count=d['poses'];variant=d['variant']
                    if type(count) is not int or not 0<=count<=48 or type(variant) is not int or not 0<=variant<3:raise ValueError('invalid progress')
                    payload={'poses':count,'variant':variant,'status':'complete' if d.get('status')=='complete' else 'waiting'}
                except (OSError,ValueError,TypeError,KeyError):
                    payload={'poses':0,'variant':0,'status':'not-started'}
                self.respond(200,'application/json',json.dumps(payload).encode());return
            if self.path not in assets:self.respond(404,'text/plain',b'Not found');return
            typ,data=assets[self.path];self.respond(200,typ,data)
        def do_POST(self):
            # Only explicit same-origin JSON target settings; no general file write.
            if self.path!='/api/target':self.respond(404,'text/plain',b'Not found');return
            if self.headers.get('Origin')!='http://'+self.headers.get('Host','') or self.headers.get('Content-Type','').split(';')[0]!='application/json':
                self.respond(403,'text/plain',b'Same-origin JSON required');return
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 1<=n<=2048:raise ValueError('invalid body length')
                self.connection.settimeout(3.)
                d=target_payload(json.loads(self.rfile.read(n)));save_state(state,d)
            except (ValueError,OSError,TypeError,KeyError) as e:self.respond(400,'text/plain',str(e).encode());return
            print('Phone target saved:',d['target'],round(d['square_mm'],3),'mm/square',flush=True)
            self.respond(200,'application/json',json.dumps({'saved':True,'session_id':d['session_id']}).encode())
    return ThreadingHTTPServer((bind,port),Handler)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bind',default='127.0.0.1');p.add_argument('--port',type=int,default=8770)
    a=p.parse_args();server=make_server(a.bind,a.port)
    print(f'Phone target server http://{a.bind}:{server.server_port}/',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
if __name__=='__main__':main()
