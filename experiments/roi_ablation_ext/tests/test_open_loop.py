import unittest

import numpy as np
import torch

from experiments.roi_ablation import stage02_runner as stage02
from experiments.roi_ablation.roi_methods import pack_rois
from experiments.roi_ablation_ext import caches
from experiments.roi_ablation_ext.detector import DEFAULT_WEIGHTS, CocoPersonDetector
from experiments.roi_ablation_ext.open_loop import frame_gt
from experiments.roi_ablation_ext.profiles import (
    PAD_PAPER_PADDING,
    PROFILES,
    get_profile,
    paper_pad_base_method,
)


def _full_row(order, video, frame_index, detections, hw=(1080, 1920), input_hw=(352, 640)):
    return {
        "frame_order_index": order,
        "frame_id": f"{video}:{frame_index}",
        "video_id": video,
        "frame_index": frame_index,
        "frame_hw": list(hw),
        "model_input_hw": list(input_hw),
        "detections": detections,
    }


def _det(box, conf=0.9):
    return {"bbox": list(box), "class": "person", "confidence": conf}


class RoiDerivationTests(unittest.TestCase):
    def test_open_loop_uses_previous_frame_and_forces_first_frame(self):
        rows = [
            _full_row(0, "A", 1, [_det((100, 100, 200, 300))]),
            _full_row(1, "A", 2, []),
            _full_row(2, "A", 3, [_det((10, 10, 50, 90), conf=0.05)]),
            _full_row(3, "A", 4, []),
        ]
        rois = caches.derive_roi_rows(rows, operational_conf=0.4, padding=32)
        self.assertEqual(rois[0]["candidate_roi_count"], 0)
        self.assertTrue(rois[0]["forced_full_frame"])
        # frame 2 gets ROIs from frame 1's confident detection, padded in model pixels
        self.assertEqual(rois[1]["candidate_roi_count"], 1)
        self.assertFalse(rois[1]["forced_full_frame"])
        pad_x = 32 * 1920 / 640
        x1, y1, x2, y2 = rois[1]["candidate_rois_xyxy"][0]
        self.assertEqual(x1, int(100 - pad_x))
        self.assertEqual(x2, int(200 + pad_x))
        # frame 3 gets nothing (frame 2 was empty); frame 4 nothing (low-confidence det filtered)
        self.assertTrue(rois[2]["forced_full_frame"])
        self.assertTrue(rois[3]["forced_full_frame"])

    def test_tracker_resets_between_sequences(self):
        rows = [
            _full_row(0, "A", 1, [_det((100, 100, 200, 300))]),
            _full_row(1, "B", 1, [], hw=(480, 640), input_hw=(480, 640)),
        ]
        rois = caches.derive_roi_rows(rows, 0.4, 32)
        self.assertEqual(rois[1]["candidate_roi_count"], 0)

    def test_periodic_keyframe_is_forced(self):
        rows = [_full_row(0, "A", 9, [_det((100, 100, 200, 300))]),
                _full_row(1, "A", 10, [_det((100, 100, 200, 300))])]
        rois = caches.derive_roi_rows(rows, 0.4, 32)
        self.assertEqual(rois[1]["forced_fallback_reason"], "periodic_keyframe")


class GtTests(unittest.TestCase):
    def test_coverage_input_excludes_ignore_regions(self):
        targets = {
            "orig_size": (100, 200),
            "bboxes": torch.tensor([[0.1, 0.1, 0.2, 0.5], [0.5, 0.5, 0.6, 0.9]]),
            "difficult": torch.tensor([0, 1]),
        }
        gt_all, diff, gt_real = frame_gt(targets)
        self.assertEqual(len(gt_all["person"]), 2)
        self.assertEqual(diff["person"], [0, 1])
        self.assertEqual(len(gt_real["person"]), 1)
        self.assertAlmostEqual(gt_real["person"][0][2], 40.0, places=4)


class PadFillTests(unittest.TestCase):
    def _packed(self):
        image = torch.rand(1, 3, 192, 320)
        image_hwc = image[0].permute(1, 2, 0).numpy()
        # canvas taller than the 192-px-high tensor => black bands (as PAD-256 at long side 320)
        packed = pack_rois(image_hwc, [[10, 10, 60, 90]], canvas_hw=(256, 256))
        self.assertTrue(packed.success)
        return image_hwc, packed

    def test_frozen_fill_is_negative_and_clamps_to_black(self):
        image_hwc, packed = self._packed()
        canvas = stage02._black_filled_packed_tensor(image_hwc, packed)
        self.assertLess(float(canvas.min()), 0.0)  # ImageNet-normalized "black"
        clamped = canvas.clamp(0.0, 1.0)  # what CocoPersonDetector does to its input
        mask = torch.ones(256, 256, dtype=torch.bool)
        for tile in packed.tiles:
            dx1, dy1, dx2, dy2 = tile.destination_box
            mask[dy1:dy2, dx1:dx2] = False
        self.assertTrue(mask.any())
        self.assertTrue(torch.all(clamped[0][:, mask] == 0.0))
        tile = packed.tiles[0]
        sx1, sy1, sx2, sy2 = tile.source_box
        dx1, dy1, dx2, dy2 = tile.destination_box
        np.testing.assert_allclose(
            clamped[0, :, dy1:dy2, dx1:dx2].permute(1, 2, 0).numpy(),
            image_hwc[sy1:sy2, sx1:sx2], atol=1e-6)

    @unittest.skipUnless(DEFAULT_WEIGHTS.is_file(), "weights not downloaded")
    def test_detector_network_never_sees_negative_pixels(self):
        detector = CocoPersonDetector(DEFAULT_WEIGHTS).eval()
        seen = []
        hook = detector._yolo.model.register_forward_pre_hook(
            lambda _m, inputs: seen.append(float(inputs[0].min())))
        try:
            batch = torch.full((1, 3, 128, 128), -2.1)
            detector(batch)
        finally:
            hook.remove()
        self.assertEqual(seen, [0.0])


class PadPaperTests(unittest.TestCase):
    def test_paper_rois_are_unpadded_and_fit_where_padded_do_not(self):
        rows = [_full_row(0, "A", 1, [_det((400, 300, 700, 500))]),
                _full_row(1, "A", 2, [])]
        padded = caches.derive_roi_rows(rows, 0.4, 128)[1]["candidate_rois_xyxy"][0]
        paper = caches.derive_roi_rows(rows, 0.4, PAD_PAPER_PADDING)[1]["candidate_rois_xyxy"][0]
        self.assertEqual(paper, [400, 300, 700, 500])  # raw detection, no enlargement
        self.assertLess(padded[0], paper[0])
        # In model space (352x640 input of a 1080x1920 frame): padded ROI no longer fits a
        # 160x160 canvas slot, the raw one does (greedy expansion then adds the context).
        image = np.zeros((192, 320, 3), dtype=np.float32)
        scale = 320 / 1920
        to_model = lambda b: [v * scale for v in b]  # noqa: E731
        self.assertFalse(pack_rois(image, [[int(v) for v in to_model(padded)]], (160, 160)).success)
        result = pack_rois(image, [[int(v) for v in to_model(paper)]], (160, 160))
        self.assertTrue(result.success)
        tile = result.tiles[0]
        self.assertGreater(tile.source_box[2] - tile.source_box[0], 300 * scale)  # context added

    def test_method_name_mapping(self):
        self.assertEqual(paper_pad_base_method("PADP-160"), "PAD-160")
        self.assertIsNone(paper_pad_base_method("PAD-160"))
        self.assertIsNone(paper_pad_base_method("FULL"))


@unittest.skipUnless(DEFAULT_WEIGHTS.is_file(), "weights not downloaded")
class DetectorLayoutTests(unittest.TestCase):
    def test_every_input_reaches_the_network_channels_last(self):
        detector = CocoPersonDetector(DEFAULT_WEIGHTS).eval()
        seen = []
        hook = detector._yolo.model.register_forward_pre_hook(
            lambda _m, inputs: seen.append(inputs[0].is_contiguous(memory_format=torch.channels_last)))
        try:
            full = torch.rand(1, 3, 128, 192).contiguous(memory_format=torch.channels_last)
            detector(full)                                           # dataset-style tensor
            detector(torch.rand(1, 3, 128, 192))                     # NCHW (synthetic / canvas)
            detector(full[:, :, 32:96, 32:128])                      # strided crop view
        finally:
            hook.remove()
        self.assertEqual(seen, [True, True, True])


class SelectionTests(unittest.TestCase):
    def test_write_and_load_selection_is_immutable(self):
        import tempfile
        from pathlib import Path
        from experiments.roi_ablation_ext.open_loop import _load_selection, write_selection
        profile = get_profile(320)
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError):
                _load_selection(Path(root), profile)
            write_selection(Path(root), profile, 0.1, [32, 8, 8], "n", ["e"])
            selection = _load_selection(Path(root), profile)
            self.assertEqual(selection["operating_points"], [8, 32])
            self.assertEqual(selection["operational_conf"], 0.1)
            with self.assertRaises(FileExistsError):
                write_selection(Path(root), profile, 0.1, [8], "n", [])


class ProfileTests(unittest.TestCase):
    def test_methods_and_canvases(self):
        self.assertEqual(get_profile(320).methods[-6:], (
            "PAD-160", "PAD-192", "PAD-256", "PADP-160", "PADP-192", "PADP-256"))
        self.assertEqual(get_profile(640).methods[-6:], (
            "PAD-320", "PAD-384", "PAD-512", "PADP-320", "PADP-384", "PADP-512"))
        self.assertEqual(sorted(PROFILES), [320, 640, 1920])
        self.assertEqual(get_profile(1920).methods[-6:], (
            "PAD-960", "PAD-1152", "PAD-1536", "PADP-960", "PADP-1152", "PADP-1536"))

    def test_padding_grids_scale(self):
        self.assertEqual(get_profile(640).padding_grid, tuple(v * 2 for v in get_profile(320).padding_grid))


if __name__ == "__main__":
    unittest.main()
