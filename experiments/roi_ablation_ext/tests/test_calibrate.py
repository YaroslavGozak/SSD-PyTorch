import unittest

import numpy as np

from experiments.roi_ablation_ext.calibrate import detectable_flags, roi_coverage


class CoverageTests(unittest.TestCase):
    def test_full_partial_and_none(self):
        gt = np.asarray([[100, 100, 200, 300], [400, 100, 500, 300], [800, 100, 900, 300]],
                        dtype=np.float32)
        rois = [[80, 80, 220, 320], [400, 100, 450, 300]]
        fractions, area = roi_coverage(rois, gt, (1080, 1920))
        self.assertAlmostEqual(fractions[0], 1.0, places=2)
        self.assertAlmostEqual(fractions[1], 0.5, delta=0.05)
        self.assertEqual(fractions[2], 0.0)
        self.assertGreater(area, 0.0)

    def test_roi_union_not_double_counted(self):
        gt = np.asarray([[100, 100, 200, 200]], dtype=np.float32)
        rois = [[90, 90, 160, 210], [140, 90, 210, 210]]  # overlapping, union covers the box
        fractions, _ = roi_coverage(rois, gt, (1080, 1920))
        self.assertAlmostEqual(fractions[0], 1.0, places=2)

    def test_detectable_flags(self):
        row = {"detections": [
            {"bbox": [100, 100, 200, 300], "class": "person", "confidence": 0.9},
            {"bbox": [0, 0, 10, 10], "class": "person", "confidence": 0.9},
        ]}
        gt = [[102, 100, 202, 300, 0, 1, 1.0], [500, 500, 600, 700, 0, 2, 1.0],
              [300, 300, 340, 400, 2, 3, 0.1]]  # last is an ignore region: not a scored GT
        flags = detectable_flags(row, gt)
        self.assertEqual(flags.tolist(), [True, False])


if __name__ == "__main__":
    unittest.main()
