import unittest
from head_target import TargetMailbox
from head_selection import HeadSelection

class TargetTests(unittest.TestCase):
    def test_mailbox_freshness(self):
        m=TargetMailbox();m.put(4,.3,.4)
        self.assertEqual(m.take(8),(4,.3,.4))
        self.assertIsNone(m.take(8))
        m.put(4,.2,.2);self.assertIsNone(m.take(10))
        with self.assertRaises(ValueError):m.put(0,float('nan'),0)
    def test_explicit_selection(self):
        h=HeadSelection();a=[280,150,80,80];b=[80,150,80,80]
        self.assertEqual(h.choose([a],0,640,480),0);g=h.generation
        self.assertEqual(h.choose([a,b],.03,640,480,target=(100,180)),1)
        self.assertEqual(h.generation,g+1)
        self.assertEqual(h.choose([b,a],.06,640,480),0)
        self.assertIsNone(h.choose([a,b],.09,640,480,target=(0,0)))
        self.assertEqual(h.choose([b,a],.12,640,480),0)
    def test_local_http_selection(self):
        import json,re,time,urllib.request,urllib.error
        from threading import Thread
        from preview import Publisher,server_for
        class Source:
            head_target=TargetMailbox()
            def __iter__(self):
                for i in range(100):
                    yield {'mode':'webcam','sequence':i,'capture_s':i*.04}
                    time.sleep(.04)
        source=Source();p=Publisher(source);s=server_for(p,0)
        thread=Thread(target=s.serve_forever,daemon=True);thread.start();p.thread.start()
        url=f'http://127.0.0.1:{s.server_port}'
        try:
            with urllib.request.urlopen(url) as r:page=r.read().decode()
            token=re.search(r"const recordingToken='([^']+)'",page)[1]
            for _ in range(20):
                with urllib.request.urlopen(url+'/snapshot') as r:row=json.load(r)
                if row.get('status')=='running':break
                time.sleep(.01)
            seq=row['sequence']
            def send(data,valid=True):
                req=urllib.request.Request(url+'/head-target',data=json.dumps(data).encode(),headers={'Origin':url,'Content-Type':'application/json','X-OpticalTrack-Token':token if valid else 'wrong'})
                with urllib.request.urlopen(req) as r:return r.status
            with self.assertRaises(urllib.error.HTTPError) as err:send({'sequence':seq,'x':.3,'y':.4},False)
            self.assertEqual(err.exception.code,403)
            self.assertEqual(send({'sequence':seq,'x':.3,'y':.4}),200)
            self.assertEqual(source.head_target.take(seq),(seq,.3,.4))
            with self.assertRaises(urllib.error.HTTPError) as err:send({'sequence':seq+100,'x':.3,'y':.4})
            self.assertEqual(err.exception.code,400)
        finally:s.shutdown();s.server_close();p.close();thread.join()
