import unittest
from face_preview import single_box
class FacePreviewTests(unittest.TestCase):
    def test_unique_box(self):
        self.assertEqual(single_box([(10,20,50,60)],640,480),[10,20,50,60])
        self.assertIsNone(single_box([],640,480))
        self.assertIsNone(single_box([(10,20,50,60),(20,20,50,60)],640,480))
        self.assertIsNone(single_box([(630,20,50,60)],640,480))
