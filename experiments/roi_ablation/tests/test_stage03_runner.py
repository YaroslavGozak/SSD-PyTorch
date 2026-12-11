import unittest

from experiments.roi_ablation.stage03_runner import (
    FORMATIONS,
    SORT_PARAMETERS,
    _build_tracker,
    _full_fallback_reason,
    _make_configuration_rows,
    _slice_indices,
    _validate_sequence_order,
)
from tools.trackers.sort_tracker import SortTracker
from tools.trackers.static_padding_tracker import StaticPaddingTracker


class Stage03ConfigurationTests(unittest.TestCase):
    def test_matrix_has_one_shared_full_baseline_and_both_formations(self):
        configurations = _make_configuration_rows("yolo26n")
        full = [row for row in configurations if row["method"] == "FULL"]
        self.assertEqual(len(full), 1)
        self.assertEqual(full[0]["formation"], "COMMON")

        for formation in FORMATIONS:
            rows = [
                row for row in configurations
                if row["formation"] == formation
            ]
            self.assertEqual(
                [row["method"] for row in rows],
                [
                    "NONE", "OVERLAP", "FCG", "CA", "FULL-TECH",
                    "PAD-160", "PAD-192", "PAD-256",
                ],
            )
        self.assertEqual(len(configurations), 17)

    def test_trackers_share_frozen_confidence_and_padding_but_keep_policy(self):
        selection = {"operational_conf": 0.1, "padding": 64}
        static = _build_tracker("STATIC", selection, (320, 320))
        sort = _build_tracker("SORT", selection, (320, 320))

        self.assertIsInstance(static, StaticPaddingTracker)
        self.assertEqual(static.conf_det_min, 0.1)
        self.assertEqual(static.pad_x, 64)
        self.assertEqual(static.hold_last_for_frames, 0)
        self.assertIsInstance(sort, SortTracker)
        self.assertEqual(sort.conf_det_min, 0.1)
        self.assertEqual(sort.pad_x, 64)
        self.assertEqual(sort.max_age, SORT_PARAMETERS["max_age"])
        self.assertEqual(sort.hold_last_for_frames, SORT_PARAMETERS["hold_last_for_frames"])

    def test_full_frame_fallback_uses_no_roi_before_keyframe_reason(self):
        self.assertEqual(_full_fallback_reason([], 10), "no_segments")
        self.assertEqual(_full_fallback_reason([[1, 2, 3, 4]], 10), "periodic_keyframe")
        self.assertEqual(_full_fallback_reason([[1, 2, 3, 4]], 11), "")

    def test_target_slice_is_filtered_after_all_context_rows_are_present(self):
        rows = [
            {"frame_id": "v:0", "video_id": "v", "frame_index": 0},
            {"frame_id": "v:1", "video_id": "v", "frame_index": 1},
            {"frame_id": "v:2", "video_id": "v", "frame_index": 2},
        ]

        self.assertEqual(
            _slice_indices("target_all", rows, set(), {"v:2"}),
            [2],
        )
        self.assertEqual(
            _slice_indices("target_final_candidate", rows, {("v", 0)}, {"v:0", "v:2"}),
            [2],
        )

    def test_source_video_rows_must_be_contiguous_and_ordered(self):
        _validate_sequence_order([
            {"video_id": "a", "frame_index": 0},
            {"video_id": "a", "frame_index": 1},
            {"video_id": "b", "frame_index": 0},
        ])
        with self.assertRaisesRegex(ValueError, "interleaves video"):
            _validate_sequence_order([
                {"video_id": "a", "frame_index": 0},
                {"video_id": "b", "frame_index": 0},
                {"video_id": "a", "frame_index": 1},
            ])
        with self.assertRaisesRegex(ValueError, "contiguous and ordered"):
            _validate_sequence_order([
                {"video_id": "a", "frame_index": 0},
                {"video_id": "a", "frame_index": 2},
            ])


if __name__ == "__main__":
    unittest.main()
