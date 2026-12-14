import unittest
from stereo_display import DisplayHold
class TestDisplayHold(unittest.TestCase):
    def test_dropout_and_expiry(self):
        h=DisplayHold()
        self.assertEqual(h.get(0)[1],'WAITING')
        h.update('good',1,1.1)
        self.assertEqual(h.get(1.2)[:2],('good','FRESH'))
        h.update(None,1.3,1.4,False)
        self.assertEqual(h.get(1.4)[:2],('good','HELD'))
        h.update('stale',1.2,1.9)
        self.assertEqual(h.get(1.9)[:2],('good','HELD'))
        self.assertEqual(h.get(2.6)[:2],(None,'LOST'))
        h.update('new',2.7,2.8)
        self.assertEqual(h.get(2.8)[:2],('new','FRESH'))
    def test_independent_channels(self):
        a,b=DisplayHold(),DisplayHold()
        a.update('hand',0,.1);b.update('face',0,.1)
        a.update(None,.2,.3,False);b.update('new face',.2,.3)
        self.assertEqual(a.get(.3)[:2],('hand','HELD'))
        self.assertEqual(b.get(.3)[:2],('new face','FRESH'))
if __name__=='__main__':unittest.main()
