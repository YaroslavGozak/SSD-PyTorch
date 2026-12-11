import unittest

from experiments.roi_ablation.stage02_runner import (
    _build_tracker,
    _detection_geometry_shift,
    _fallback_reason,
    _gt_coverage,
    _methods_for_model,
    _model_input_size,
    _model_roi_grid,
    _roi_input_hash,
    _scale_model_box,
    _validate_partition,
)


class Stage02CacheProtocolTests(unittest.TestCase):
    def test_partition_requires_exact_disjoint_source_coverage(self):
        source = [
            {"video_id": "a", "frame_index": 1, "image": "a1", "label": "l1",
             "gt": [[1, 0.5, 0.5, 0.2, 0.2]]},
            {"video_id": "b", "frame_index": 2, "image": "b2", "label": "l2",
             "gt": []},
        ]
        pilot = [{
            "video_id": "a", "frame_index": "1", "image": "a1", "label": "l1",
            "gt_json": "[[1, 0.5, 0.5, 0.2, 0.2]]",
        }]
        final = [{
            "video_id": "b", "frame_index": "2", "image": "b2", "label": "l2",
            "gt_json": "[]",
        }]

        result = _validate_partition(source, pilot, final)

        self.assertEqual(result["source_frames"], 2)
        self.assertEqual(result["pilot_frames"], 1)
        self.assertEqual(result["final_candidate_frames"], 1)
        self.assertTrue(result["partition_exact"])

    def test_partition_rejects_ground_truth_substitution(self):
        source = [{
            "video_id": "a", "frame_index": 1, "image": "a1", "label": "l1",
            "gt": [],
        }]
        pilot = [{
            "video_id": "a", "frame_index": "1", "image": "a1", "label": "l1",
            "gt_json": "[[1, 0.5, 0.5, 0.2, 0.2]]",
        }]

        with self.assertRaisesRegex(ValueError, "GT differs"):
            _validate_partition(source, pilot, [])

    def test_empty_roi_fallback_precedes_periodic_keyframe(self):
        self.assertEqual(_fallback_reason([], 20), "no_segments")
        self.assertEqual(_fallback_reason([[1, 2, 3, 4]], 20), "periodic_keyframe")
        self.assertEqual(_fallback_reason([[1, 2, 3, 4]], 21), "")

    def test_roi_input_identity_is_stable_and_content_sensitive(self):
        rois = [[1, 2, 3, 4]]
        first = _roi_input_hash("video:1", rois)
        self.assertEqual(first, _roi_input_hash("video:1", rois))
        self.assertNotEqual(first, _roi_input_hash("video:2", rois))
        self.assertNotEqual(first, _roi_input_hash("video:1", [[1, 2, 4, 4]]))


class Stage02GeometryTests(unittest.TestCase):
    def test_coverage_requires_one_segment_to_cover_each_object(self):
        gt = {"car": [[10, 10, 30, 30], [40, 10, 60, 30]]}
        result = _gt_coverage(
            gt,
            [[10, 10, 20, 30], [20, 10, 30, 30], [40, 10, 60, 30]],
            (100, 100),
        )
        self.assertEqual(result, {
            "gt_count": 2,
            "fully_covered": 1,
            "covered_90_percent": 1,
        })

    def test_model_coordinate_mapping_conservatively_scales_odd_frame(self):
        self.assertEqual(
            _scale_model_box([1, 2, 319, 319], (320, 320), (481, 853)),
            [2, 3, 851, 480],
        )

    def test_detection_geometry_matches_same_class_centers(self):
        reference = [
            {"class": "car", "bbox": [10, 10, 30, 30]},
            {"class": "bird", "bbox": [50, 50, 60, 60]},
        ]
        candidate = [
            {"class": "car", "bbox": [12, 10, 32, 30]},
            {"class": "bird", "bbox": [50, 50, 60, 60]},
        ]

        result = _detection_geometry_shift(reference, candidate, (100, 100))

        self.assertEqual(result["matched_same_class_detections"], 2)
        self.assertAlmostEqual(result["mean_center_shift_pixels"], 1.0)


class Stage04TrackerAlignmentTests(unittest.TestCase):
    def test_tracker_uses_frozen_confidence_scaled_padding_and_no_hold(self):
        tracker = _build_tracker(
            {"operational_conf": 0.5, "padding": 128},
            (320, 320),
        )

        result = tracker.update([
            {"bbox": [600, 300, 700, 400], "class": "car", "confidence": 0.5},
            {"bbox": [10, 10, 20, 20], "class": "car", "confidence": 0.49},
        ], (640, 1280))

        self.assertEqual(len(result["rois"]), 1)
        self.assertEqual(result["rois"][0]["roi"], [88, 44, 1212, 639])
        self.assertEqual(tracker.update([], (640, 1280))["rois"], [])

    def test_model_input_size_accepts_locked_scalar_or_hw_pair(self):
        self.assertEqual(_model_input_size(320), (320, 320))
        self.assertEqual(_model_input_size([320, 320]), (320, 320))
        with self.assertRaisesRegex(ValueError, "positive"):
            _model_input_size([320, 0])


class Stage02ModelSupportTests(unittest.TestCase):
    def test_yolo_uses_stride_aligned_crops_and_pad_canvases(self):
        self.assertEqual(_model_roi_grid("yolo26n"), 32)
        self.assertEqual(
            _methods_for_model("yolo26n"),
            (
                "FULL", "NONE", "OVERLAP", "FCG", "CA", "FULL-TECH",
                "PAD-160", "PAD-192", "PAD-256",
            ),
        )
        self.assertTrue(all(size % 32 == 0 for size in (160, 192, 256)))

    def test_ssd_keeps_original_pad_variants(self):
        self.assertEqual(_model_roi_grid("roi_ssd_mobilenet"), 1)
        self.assertEqual(
            _methods_for_model("roi_ssd_mobilenet"),
            (
                "FULL", "NONE", "OVERLAP", "FCG", "CA", "FULL-TECH",
                "PAD-150", "PAD-192", "PAD-256",
            ),
        )


if __name__ == "__main__":
    unittest.main()
