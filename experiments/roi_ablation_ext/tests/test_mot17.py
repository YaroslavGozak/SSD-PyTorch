import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from dataset.mot17 import (
    GtPolicy,
    Mot17Dataset,
    load_sequence_frames,
    stride_aligned_hw,
    video_id_from_sequence,
)
from experiments.roi_ablation_ext.evaluation import (
    drop_detections_matching_ignore,
    evaluate_with_ignores,
)
from tools.helpers.pipeline import extract_gt_for_map


def _write_sequence(root, name="MOT17-99-FRCNN", width=64, height=48, length=3, gt_rows=()):
    sequence = Path(root) / name
    (sequence / "img1").mkdir(parents=True)
    (sequence / "gt").mkdir()
    (sequence / "seqinfo.ini").write_text(
        f"[Sequence]\nname={name}\nimDir=img1\nframeRate=30\nseqLength={length}\n"
        f"imWidth={width}\nimHeight={height}\nimExt=.jpg\n",
        encoding="utf-8",
    )
    for index in range(1, length + 1):
        image = np.full((height, width, 3), index * 20, dtype=np.uint8)
        cv2.imwrite(str(sequence / "img1" / f"{index:06d}.jpg"), image)
    (sequence / "gt" / "gt.txt").write_text(
        "\n".join(",".join(str(v) for v in row) for row in gt_rows) + "\n", encoding="utf-8"
    )
    return sequence


class GtPolicyTest(unittest.TestCase):
    def test_classification(self):
        policy = GtPolicy()
        self.assertEqual(policy.classify(1, 1, 0.9), "")
        self.assertEqual(policy.classify(1, 1, 0.25), "")
        self.assertEqual(policy.classify(1, 1, 0.2499), "low_visibility")
        self.assertEqual(policy.classify(1, 0, 1.0), "not_considered")
        for cls in (2, 7, 8, 12):
            self.assertEqual(policy.classify(cls, 0, 1.0), "distractor_class")
        for cls in (3, 4, 5, 6, 9, 10, 11):
            self.assertIsNone(policy.classify(cls, 0, 1.0))

    def test_video_id_strips_detector_suffix(self):
        self.assertEqual(video_id_from_sequence("MOT17-04-FRCNN"), "MOT17-04")


class SequenceLoadingTest(unittest.TestCase):
    def test_every_frame_kept_boxes_clipped_and_degenerate_dropped(self):
        rows = [
            # frame, id, x, y, w, h, flag, class, visibility
            (1, 1, 10, 10, 20, 30, 1, 1, 0.9),      # scored
            (1, 2, 50, 40, 30, 30, 1, 1, 0.8),      # clipped to the frame
            (1, 3, 0, 0, 5, 5, 1, 1, 0.1),          # low visibility -> ignore
            (1, 4, 5, 5, 10, 10, 0, 7, 1.0),        # static person -> ignore
            (1, 5, 5, 5, 10, 10, 0, 3, 1.0),        # car -> discarded
            (3, 6, 70, 10, 10, 10, 1, 1, 1.0),      # fully outside -> degenerate
        ]
        with tempfile.TemporaryDirectory() as tmp:
            sequence = _write_sequence(tmp, gt_rows=rows)
            info, frames, stats = load_sequence_frames(sequence, GtPolicy())
        self.assertEqual([f["frame_index"] for f in frames], [1, 2, 3])
        self.assertEqual(len(frames[1]["gt"]), 0)  # empty frame retained
        self.assertEqual(len(frames[2]["gt"]), 0)
        codes = sorted(box[4] for box in frames[0]["gt"])
        self.assertEqual(codes, [0, 0, 1, 2])
        clipped = [b for b in frames[0]["gt"] if b[5] == 2][0]
        self.assertEqual(clipped[:4], [50.0, 40.0, 64.0, 48.0])
        self.assertEqual(stats["gt_scored"], 2)
        self.assertEqual(stats["ignore_low_visibility"], 1)
        self.assertEqual(stats["ignore_distractor_class"], 1)
        self.assertEqual(stats["discarded_other_class"], 1)
        self.assertEqual(stats["discarded_degenerate"], 1)
        self.assertEqual(stats["clipped"], 1)


class StrideAlignedSizeTest(unittest.TestCase):
    def test_documented_sizes(self):
        self.assertEqual(stride_aligned_hw((1080, 1920), 640), (352, 640))
        self.assertEqual(stride_aligned_hw((1080, 1920), 320), (192, 320))
        self.assertEqual(stride_aligned_hw((480, 640), 640), (480, 640))
        self.assertEqual(stride_aligned_hw((480, 640), 320), (256, 320))

    def test_portrait_and_alignment_invariant(self):
        self.assertEqual(stride_aligned_hw((1920, 1080), 640), (640, 352))
        for hw in [(1080, 1920), (480, 640), (540, 960), (720, 1280), (1071, 1904)]:
            for long_side in (320, 640):
                height, width = stride_aligned_hw(hw, long_side)
                self.assertEqual(height % 32, 0)
                self.assertEqual(width % 32, 0)
                self.assertEqual(max(height, width), long_side)

    def test_distortion_is_small(self):
        for hw in [(1080, 1920), (480, 640)]:
            for long_side in (320, 640):
                height, width = stride_aligned_hw(hw, long_side)
                aspect_ratio_change = (height / width) / (hw[0] / hw[1])
                self.assertLess(abs(aspect_ratio_change - 1.0), 0.08)

    def test_native_profile_and_no_upscaling(self):
        from dataset.mot17 import native_capped_long_side
        # 1080 is nearest to 1088 (not 1056) in log-ratio terms: 1920x1080 -> 1088x1920
        self.assertEqual(stride_aligned_hw((1080, 1920), 1920), (1088, 1920))
        self.assertEqual(native_capped_long_side((1080, 1920), 1920), 1920)
        # 640x480 is never upscaled by a larger profile
        self.assertEqual(native_capped_long_side((480, 640), 1920), 640)
        self.assertEqual(stride_aligned_hw((480, 640), native_capped_long_side((480, 640), 1920)), (480, 640))
        # smaller profiles are unchanged
        self.assertEqual(native_capped_long_side((480, 640), 320), 320)
        self.assertEqual(native_capped_long_side((1080, 1920), 640), 640)

    def test_long_side_must_be_aligned(self):
        with self.assertRaises(ValueError):
            stride_aligned_hw((1080, 1920), 300)


class DatasetContractTest(unittest.TestCase):
    def test_item_matches_pipeline_contract(self):
        rows = [(1, 1, 8, 6, 16, 12, 1, 1, 0.9), (1, 2, 32, 24, 16, 12, 1, 1, 0.1)]
        with tempfile.TemporaryDirectory() as tmp:
            _write_sequence(tmp, width=64, height=64, length=2, gt_rows=rows)
            info, frames, _ = load_sequence_frames(Path(tmp) / "MOT17-99-FRCNN", GtPolicy())
            manifest = Path(tmp) / "frames.jsonl"
            with manifest.open("w", encoding="utf-8") as stream:
                for frame in frames:
                    stream.write(json.dumps({
                        "video_id": "MOT17-99", "frame_index": frame["frame_index"],
                        "image": f"MOT17-99-FRCNN/img1/{frame['frame_index']:06d}.jpg",
                        "width": 64, "height": 64, "fps": 30.0, "split": "evaluation",
                        "camera": "static", "gt": frame["gt"],
                    }) + "\n")
            dataset = Mot17Dataset(manifest, tmp, long_side=32, splits=["evaluation"])
            self.assertEqual(len(dataset), 2)
            tensor, targets, filename = dataset[0]
            self.assertEqual(tuple(tensor.shape), (3, 32, 32))
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertTrue(0.0 <= float(tensor.min()) and float(tensor.max()) <= 1.0)
            self.assertTrue(targets["is_first_frame"])
            self.assertFalse(dataset[1][1]["is_first_frame"])
            self.assertEqual(targets["video_id"], "MOT17-99")
            self.assertEqual(targets["difficult"].tolist(), [0, 1])
            np.testing.assert_allclose(targets["bboxes"][0].numpy(), [0.125, 0.09375, 0.375, 0.28125])
            self.assertEqual(dataset[1][1]["bboxes"].shape, (0, 4))  # empty frame kept

            # Round trip through the pipeline's GT extractor with a batch dimension.
            batch_targets = {k: [v] if k in ("bboxes", "labels", "difficult") else v
                             for k, v in targets.items()}
            gt, difficult = extract_gt_for_map(batch_targets, dataset.idx2label, 64, 64)
            self.assertEqual(list(gt), ["person"])
            self.assertEqual(difficult["person"], [0, 1])
            np.testing.assert_allclose(gt["person"][0], [8, 6, 24, 18], atol=1e-4)


class IgnoreAwareEvaluationTest(unittest.TestCase):
    def test_ignore_region_does_not_steal_a_real_match(self):
        # Detection overlaps the real GT (IoU 0.83) and an ignore box more
        # tightly (IoU 0.88): the real GT must still be matched.
        real = {"person": [[0, 0, 10, 10]]}
        ignore = {"person": [[0, 0, 10, 10.5]]}
        detections = {"person": [[0, 0, 10, 12, 0.9]]}
        kept, dropped = drop_detections_matching_ignore(detections, real, ignore, 0.5)
        self.assertEqual(dropped, 0)
        self.assertEqual(len(kept["person"]), 1)

    def test_unmatched_detection_on_ignore_is_dropped_not_fp(self):
        gt = [{"person": [[0, 0, 10, 10], [50, 50, 60, 60]]}]
        difficult = [{"person": [0, 1]}]
        hit = {"person": [[0, 0, 10, 10, 0.9], [50, 50, 60, 60, 0.8]]}
        miss = {"person": [[0, 0, 10, 10, 0.9], [90, 90, 99, 99, 0.8]]}
        result = evaluate_with_ignores([hit], gt, difficult)
        self.assertAlmostEqual(result["mAP50"], 1.0, places=5)
        self.assertEqual(result["detections_ignored_at_50"], 1)
        # A false positive away from any ignore region must still be penalized;
        # rank it first so it lowers precision before the true positive.
        miss_first = {"person": [[90, 90, 99, 99, 0.95], [0, 0, 10, 10, 0.9]]}
        penalized = evaluate_with_ignores([miss_first], gt, difficult)
        self.assertLess(penalized["mAP50"], 1.0)
        self.assertEqual(penalized["detections_ignored_at_50"], 0)
        self.assertAlmostEqual(evaluate_with_ignores([miss], gt, difficult)["recall50"], 1.0)

    def test_missing_an_ignore_region_is_not_a_false_negative(self):
        gt = [{"person": [[0, 0, 10, 10], [50, 50, 60, 60]]}]
        difficult = [{"person": [0, 1]}]
        result = evaluate_with_ignores([{"person": [[0, 0, 10, 10, 0.9]]}], gt, difficult)
        self.assertAlmostEqual(result["recall50"], 1.0, places=5)
        self.assertEqual(result["scored_gt"], 1)
        self.assertEqual(result["ignore_regions"], 1)


if __name__ == "__main__":
    unittest.main()
