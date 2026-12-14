import json,tempfile,threading,unittest,urllib.request,urllib.error
from pathlib import Path
import cv2,numpy as np
from phone_calibration_server import make_server,target_payload
from stereo_calibrate import board
class Tests(unittest.TestCase):
    def test_local_server(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'target.json';s=make_server('127.0.0.1',0,path)
            t=threading.Thread(target=s.serve_forever,daemon=True);t.start()
            root=f'http://127.0.0.1:{s.server_port}'
            try:
                self.assertIn(b'Phone target',urllib.request.urlopen(root).read())
                for name,cols,rows in [('phone',5,3),('standard',7,5)]:
                    im=cv2.imdecode(np.frombuffer(urllib.request.urlopen(root+'/target/'+name+'.png').read(),np.uint8),0)
                    self.assertEqual(im.shape,(rows*200,cols*200))
                    # White background/quiet zone surrounds the image in the browser.
                    im=cv2.copyMakeBorder(im,40,40,40,40,cv2.BORDER_CONSTANT,value=255)
                    _,ids,_,_=cv2.aruco.CharucoDetector(board(phone=name=='phone')).detectBoard(im)
                    self.assertEqual(len(ids),(cols-1)*(rows-1))
                data={'target':'phone','board_width_mm':150.,'css_width':600,'source':'card'}
                request=urllib.request.Request(root+'/api/target',data=json.dumps(data).encode(),headers={'Origin':root,'Content-Type':'application/json'})
                self.assertEqual(urllib.request.urlopen(request).status,200)
                saved=json.loads(path.read_text());self.assertEqual(saved['square_mm'],30)
                bad=urllib.request.Request(root+'/api/target',data=json.dumps(data).encode(),headers={'Origin':'http://elsewhere','Content-Type':'application/json'})
                with self.assertRaises(urllib.error.HTTPError) as ex:urllib.request.urlopen(bad)
                self.assertEqual(ex.exception.code,403)
                with self.assertRaises(urllib.error.HTTPError) as ex:urllib.request.urlopen(root+'/stereo-cal.poses.json')
                self.assertEqual(ex.exception.code,404)
            finally:s.shutdown();s.server_close();t.join()
    def test_bad_scale(self):
        for w in (-1,0,10000,float('nan'),True):
            with self.assertRaises(ValueError):target_payload({'target':'phone','board_width_mm':w,'css_width':600,'source':'card'})
if __name__=='__main__':unittest.main()
