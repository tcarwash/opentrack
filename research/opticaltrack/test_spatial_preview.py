import unittest
from spatial_preview import RigidDemo,DepthPreview

class PreviewSpatialTests(unittest.TestCase):
    def test_rigid_preview_and_loss(self):
        rows=list(RigidDemo(10))
        self.assertTrue(rows[0]['rigid_poses'])
        self.assertFalse(rows[8]['rigid_poses'])
        self.assertTrue(rows[9]['rigid_poses'])
        self.assertTrue(all(not r['vr_output'] for r in rows))
    def test_depth_cloud_and_skew(self):
        rows=list(DepthPreview(limit=11))
        self.assertTrue(rows[0]['point_cloud']['xyz_m'])
        self.assertLessEqual(len(rows[0]['point_cloud']['xyz_m']),4000)
        self.assertFalse(rows[9]['point_cloud']['xyz_m'])
        self.assertEqual(rows[0]['observations'],{})
