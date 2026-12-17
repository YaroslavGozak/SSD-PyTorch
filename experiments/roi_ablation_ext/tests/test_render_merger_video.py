import unittest

import numpy as np

from experiments.roi_ablation_ext.render_merger_video import method_file, packed_canvas, tile


class RenderMergerVideoTests(unittest.TestCase):
    def test_method_file_names(self):
        self.assertEqual(method_file("FULL-TECH"), "full_tech_frames.jsonl")
        self.assertEqual(method_file("PADP-960"), "padp_960_frames.jsonl")

    def test_packed_canvas_pastes_tiles_and_skips_failures(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        frame[10:30, 20:60] = (0, 0, 255)
        packing = {"success": True, "canvas_hw": [40, 80],
                   "tiles": [{"source_box": [20, 10, 60, 30], "destination_box": [40, 20, 80, 40]}]}
        canvas = packed_canvas(frame, packing)
        self.assertEqual(canvas.shape, (40, 80, 3))
        self.assertTrue((canvas[20:40, 40:80] == (0, 0, 255)).all())
        self.assertTrue((canvas[0:20] == 114).all())
        self.assertIsNone(packed_canvas(frame, {"success": False}))

    def test_tile_pads_last_row(self):
        panels = [np.ones((4, 6, 3), dtype=np.uint8)] * 3
        self.assertEqual(tile(panels, 2).shape, (8, 12, 3))


if __name__ == "__main__":
    unittest.main()
