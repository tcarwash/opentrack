import unittest
from native_v4l2 import timestamp_kind,NativeCamera,LIB

class NativeTests(unittest.TestCase):
    def test_clock_flags(self):
        self.assertEqual(timestamp_kind(0x12000),'monotonic-soe')
        self.assertEqual(timestamp_kind(0x12004),'monotonic-soe')
        self.assertEqual(timestamp_kind(0x2000),'monotonic-other-source')
        self.assertEqual(timestamp_kind(0x10000),'unverified-clock')
        self.assertEqual(timestamp_kind(0x14000),'unverified-clock')
    @unittest.skipUnless(LIB.is_file(),'native library not built')
    def test_missing_device(self):
        with self.assertRaises(OSError):NativeCamera('/dev/opticaltrack-test-nonexistent')
if __name__=='__main__':unittest.main()
