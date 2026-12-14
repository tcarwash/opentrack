import unittest
from unittest.mock import patch
from camera_choice import select_camera,is_lifecam
class Tests(unittest.TestCase):
    def test_stable_selection(self):
        with patch('camera_choice.candidates',return_value={'/dev/video2':'usb-Microsoft_LifeCam_HD-6000-video-index0'}):
            self.assertEqual(select_camera('auto'),'/dev/video2')
            self.assertTrue(is_lifecam('/dev/video2'))
            self.assertEqual(select_camera('/dev/video6'),'/dev/video6')
        for found in ({},{'/dev/video2':'a','/dev/video4':'b'}):
            with patch('camera_choice.candidates',return_value=found):
                with self.assertRaises(ValueError):select_camera()
