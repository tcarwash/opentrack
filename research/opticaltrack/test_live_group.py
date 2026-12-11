import unittest,time,threading
from live_group import LiveGroup

class LiveTests(unittest.TestCase):
    def test_independent_and_no_metric(self):
        release=threading.Event()
        def source():
            yield {'cameras':[{'id':'x','width':100,'height':100,'jpeg':'test','landmarks':{'a':[1,2]}}],
                   'processing_ms':2.}
            release.wait(2)
        group=LiveGroup({'a':source(),'b':source()},period_s=.02)
        it=iter(group)
        try:
            for _ in range(15):
                row=next(it)
                if all(c['jpeg'] for c in row['cameras']):break
            self.assertTrue(all(c['jpeg'] for c in row['cameras']))
            self.assertEqual(row['observations'],{});self.assertIsNone(row['matched'])
            self.assertFalse(row['vr_output'])
        finally:release.set();it.close()
    def test_failed_source(self):
        def fail():
            raise RuntimeError('camera failure')
            yield
        g=LiveGroup({'a':fail(),'b':fail()})
        with self.assertRaises(RuntimeError):next(iter(g))
