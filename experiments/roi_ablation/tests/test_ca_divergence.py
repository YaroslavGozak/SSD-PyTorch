import unittest

from experiments.roi_ablation.ca_divergence import (
    _canonical_segments,
    _segments_differ,
    _validate_full_frame_fallback,
)


class SegmentSetComparisonTests(unittest.TestCase):
    def test_segment_order_does_not_create_divergence(self):
        first = [[10, 20, 30, 40], [50, 60, 70, 80]]
        reordered = [[50, 60, 70, 80], [10, 20, 30, 40]]

        self.assertEqual(_canonical_segments(first), _canonical_segments(reordered))
        self.assertFalse(_segments_differ(first, reordered))

    def test_equal_counts_with_different_geometry_are_divergent(self):
        first = [[10, 20, 30, 40], [50, 60, 70, 80]]
        changed = [[10, 20, 31, 40], [50, 60, 70, 80]]

        self.assertTrue(_segments_differ(first, changed))

    def test_segment_count_change_is_divergent(self):
        self.assertTrue(_segments_differ([[0, 0, 100, 100]], [[0, 0, 40, 100], [60, 0, 100, 100]]))


class FullTechFallbackAuditTests(unittest.TestCase):
    def setUp(self):
        self.full_row = {
            "frame_hw": [720, 1280],
            "model_input_hw": [320, 320],
            "detections": [{"class": "car", "bbox": [10, 20, 30, 40], "confidence": 0.9}],
            "inference_s": 0.01,
            "postprocess_s": 0.001,
        }
        self.coefficients = {"K_ms": 10.0, "c_ms_per_pixel": 0.001}

    def fallback_record(self, **updates):
        row = {
            "frame_id": "video:1",
            "fallback_reason": "cost_prefers_full_frame",
            "segment_cost_ms": 120.0,
            "detections": self.full_row["detections"],
            "segments_used_xyxy": [[0, 0, 1280, 720]],
            "method_segments_xyxy": [],
            "method_segment_count": 0,
            "detector_calls": 1,
            "executed_network_forwards": 0,
            "tensor_shapes_hw": [[320, 320]],
            "tensor_pixels": 320 * 320,
            "inference_s": 0.01,
            "postprocess_s": 0.001,
            "roi_formation_s": 0.002,
            "packing_s": 0.0,
            "preprocessing_s": 0.0,
            "total_latency_s": 0.013,
        }
        row.update(updates)
        return row

    def test_adaptive_fallback_validates_full_outputs_and_cost_choice(self):
        result = _validate_full_frame_fallback(
            self.fallback_record(),
            self.full_row,
            "",
            self.coefficients,
        )

        self.assertEqual(result, "adaptive")

    def test_adaptive_fallback_rejects_segment_cost_below_full_cost(self):
        with self.assertRaisesRegex(ValueError, "below full-frame cost"):
            _validate_full_frame_fallback(
                self.fallback_record(segment_cost_ms=100.0),
                self.full_row,
                "",
                self.coefficients,
            )

    def test_forced_fallback_is_classified_separately_from_adaptive_choice(self):
        record = self.fallback_record(
            fallback_reason="periodic_keyframe",
            segment_cost_ms=None,
        )

        result = _validate_full_frame_fallback(
            record,
            self.full_row,
            "periodic_keyframe",
            self.coefficients,
        )

        self.assertEqual(result, "forced")

    def test_full_frame_area_must_match_tensor_shape(self):
        with self.assertRaisesRegex(ValueError, "tensor_pixels"):
            _validate_full_frame_fallback(
                self.fallback_record(tensor_pixels=320 * 319),
                self.full_row,
                "",
                self.coefficients,
            )

    def test_total_latency_must_include_segmentation_decision_overhead(self):
        with self.assertRaisesRegex(ValueError, "omits recorded component time"):
            _validate_full_frame_fallback(
                self.fallback_record(total_latency_s=0.011),
                self.full_row,
                "",
                self.coefficients,
            )

    def test_cached_full_fallback_must_not_report_segment_preprocessing(self):
        with self.assertRaisesRegex(ValueError, "preprocessing_s"):
            _validate_full_frame_fallback(
                self.fallback_record(preprocessing_s=0.001),
                self.full_row,
                "",
                self.coefficients,
            )


if __name__ == "__main__":
    unittest.main()
