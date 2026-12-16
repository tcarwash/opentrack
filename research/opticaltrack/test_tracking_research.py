"""Offline research harness sanity checks, independent of a downloaded model."""
import unittest
import cv2
import numpy as np
from tracking_research_benchmark import extract_classic, correspond, transform
from tracking_silhouette_pose_experiment import render,fast_chamfer,rig

class ResearchTests(unittest.TestCase):
    def test_homography_benchmark_truth(self):
        rng=np.random.default_rng(8)
        image=rng.integers(0,256,(480,640,3),np.uint8)
        moved,H=transform(image,'rotation_20')
        a=extract_classic(image,'orb');b=extract_classic(moved,'orb')
        pairs=correspond(a,b,cv2.NORM_HAMMING,.77)
        self.assertGreater(len(pairs),100)
        uv=cv2.perspectiveTransform(a[0][pairs[:,0]].reshape(-1,1,2),H).reshape(-1,2)
        self.assertGreater(np.mean(np.linalg.norm(uv-b[0][pairs[:,1]],axis=1)<4),.95)
    def test_cached_symmetric_contour_loss(self):
        shapes=[([-.06,-.06,-.02],[.03,.03,.02]),([-.06,.01,-.02],[-.025,.09,.02])]
        mask=render(rig(),shapes,np.eye(3),np.array([.08,0,-.9]))
        fn=fast_chamfer(mask)
        self.assertLess(fn(mask),.01)
        shifted=render(rig(),shapes,np.eye(3),np.array([.11,0,-.9]))
        self.assertGreater(fn(shifted),5)
if __name__=='__main__':unittest.main()
