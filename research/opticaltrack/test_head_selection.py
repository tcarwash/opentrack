import unittest
from head_selection import HeadSelection
class SelectionTests(unittest.TestCase):
    def test_second_face_and_order_changes(self):
        h=HeadSelection();a=[280,150,80,80];b=[80,150,80,80]
        self.assertEqual(h.choose([a],0,640,480),0)
        self.assertEqual(h.choose([b,a],.03,640,480),1)
        self.assertEqual(h.choose([a,b],.06,640,480),0)
        self.assertIsNone(h.choose([b],.09,640,480))
        self.assertEqual(h.state,'occluded_or_ambiguous')
        self.assertEqual(h.choose([a,b],.12,640,480),0)
    def test_ambiguous_and_timeout(self):
        h=HeadSelection();a=[200,200,80,80];b=[360,200,80,80]
        self.assertIsNone(h.choose([a,b],0,640,480))
        self.assertEqual(h.choose([a],.03,640,480),0)
        self.assertIsNone(h.choose([b],.1,640,480))
        self.assertEqual(h.choose([b],.7,640,480),0)
