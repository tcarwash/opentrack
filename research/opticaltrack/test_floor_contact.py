import unittest
import numpy as np
from floor_contact import Floor,ContactTracker

class FloorTests(unittest.TestCase):
    def test_plane(self):
        f=Floor([0,2,0],-.2)
        self.assertAlmostEqual(f.height([0,.1,0]),0)
        np.testing.assert_allclose(f.project([1,.5,2]),[1,.1,2])
    def test_contact_and_release(self):
        tr=ContactTracker(Floor([0,1,0],0))
        for i in range(3):
            self.assertFalse(tr.update(i/30,[0,.025,0]).contact)
        out=tr.update(.1,[.01,.03,0])
        self.assertTrue(out.contact); self.assertEqual(out.kind,'contact_constrained')
        self.assertLess(np.linalg.norm(out.position_m-[0,.025,0]),.005)
        self.assertFalse(tr.update(.133,[.1,.025,0]).contact)
    def test_missing_and_gap(self):
        tr=ContactTracker(Floor([0,1,0],0))
        for i in range(4): tr.update(i/30,[0,.025,0])
        self.assertIsNone(tr.update(.133,None))
        self.assertFalse(tr.update(.166,[0,.025,0]).contact)
        self.assertFalse(tr.update(.5,[0,.025,0]).contact)
    def test_unsupported_not_anchor(self):
        tr=ContactTracker(Floor([0,1,0],0))
        for i in range(10):
            self.assertFalse(tr.update(i/30,[0,.025,0],supported=False).contact)
