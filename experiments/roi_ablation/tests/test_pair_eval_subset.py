import unittest

from experiments.roi_ablation.pair_eval_subset import (
    create_subset_document,
    filter_rows_to_subset,
    select_pair_eval_frames,
)


class PairEvaluationSubsetTests(unittest.TestCase):
    def setUp(self):
        self.source = [
            {"video_id": "v", "frame_index": index, "image": f"v{index}.jpg"}
            for index in range(3)
        ]
        self.rois = [
            {
                "frame_order_index": index,
                "frame_id": f"v:{index}",
                "candidate_roi_count": count,
                "forced_full_frame": forced,
                "forced_fallback_reason": reason,
                "roi_input_hash": f"hash-{index}",
            }
            for index, count, forced, reason in (
                (0, 1, True, "no_segments"),
                (1, 2, True, "periodic_keyframe"),
                (2, 2, False, ""),
            )
        ]
        self.ca_rows = [
            {
                "frame_order_index": index,
                "frame_id": f"v:{index}",
                "candidate_roi_count": count,
                "forced_full_frame": forced,
                "common_forced_fallback_reason": reason,
                "cost_candidate_evaluations": pair_evaluations,
                "roi_input_hash": f"hash-{index}",
            }
            for index, count, forced, reason, pair_evaluations in (
                (0, 1, True, "no_segments", 0),
                (1, 2, True, "periodic_keyframe", 0),
                (2, 2, False, "", 1),
            )
        ]

    def test_selects_only_frames_where_ca_actually_evaluated_pairs(self):
        selected, counts = select_pair_eval_frames(
            self.source, self.rois, self.ca_rows, enforce_frozen_counts=False
        )

        self.assertEqual([frame["frame_id"] for frame in selected], ["v:2"])
        self.assertEqual(counts, {
            "source_frames": 3,
            "zero_or_one_roi_frames": 1,
            "two_or_more_roi_frames": 2,
            "pair_evaluation_frames": 1,
            "multi_roi_periodic_keyframes": 1,
        })

    def test_rejects_pair_evaluation_without_multiple_rois(self):
        self.ca_rows[0]["cost_candidate_evaluations"] = 1

        with self.assertRaisesRegex(ValueError, "at most one ROI"):
            select_pair_eval_frames(
                self.source, self.rois, self.ca_rows, enforce_frozen_counts=False
            )

    def test_rejects_unexpected_multi_roi_frame_without_pair_evaluation(self):
        self.rois[1]["forced_full_frame"] = False
        self.rois[1]["forced_fallback_reason"] = ""
        self.ca_rows[1]["common_forced_fallback_reason"] = ""
        self.ca_rows[1]["forced_full_frame"] = False

        with self.assertRaisesRegex(ValueError, "not an expected periodic keyframe"):
            select_pair_eval_frames(
                self.source, self.rois, self.ca_rows, enforce_frozen_counts=False
            )

    def test_creates_model_specific_subset_without_assuming_800_frames(self):
        cache_metadata = {
            "source_manifest_sha256": "source-hash",
            "tracker_roi_cache_sha256": "roi-hash",
            "scope_frames": 3,
            "full_detection_cache_sha256": "full-hash",
            "cost_profile_sha256": "profile-hash",
        }

        document = create_subset_document(
            self.source,
            self.rois,
            self.ca_rows,
            cache_metadata,
            "source-hash",
            "roi-hash",
            "ca-hash",
            ".",
            subset_id="ca_pair_eval_yolo26n",
            model_name="yolo26n",
            enforce_frozen_counts=False,
        )

        self.assertEqual(document["model"], "yolo26n")
        self.assertEqual(document["subset_id"], "ca_pair_eval_yolo26n")
        self.assertEqual(document["frame_count"], 1)
        self.assertEqual(document["source_counts"]["source_frames"], 3)

    def test_filters_source_and_both_caches_in_manifest_order(self):
        source = [{"video_id": "v", "frame_index": index} for index in range(3)]
        full = [{"frame_id": f"v:{index}", "value": index} for index in range(3)]
        rois = [{"frame_id": f"v:{index}", "roi": index} for index in range(3)]
        subset = {"frames": [{"frame_id": "v:2"}, {"frame_id": "v:0"}]}

        selected_source, selected_full, selected_rois = filter_rows_to_subset(
            source, full, rois, subset
        )

        self.assertEqual([row["frame_index"] for row in selected_source], [2, 0])
        self.assertEqual([row["value"] for row in selected_full], [2, 0])
        self.assertEqual([row["roi"] for row in selected_rois], [2, 0])

    def test_rejects_subset_frame_missing_from_cache(self):
        source = [{"video_id": "v", "frame_index": 0}]
        full = [{"frame_id": "v:0"}]
        rois = [{"frame_id": "v:0"}]
        subset = {"frames": [{"frame_id": "v:missing"}]}

        with self.assertRaisesRegex(ValueError, "absent from the full cache"):
            filter_rows_to_subset(source, full, rois, subset)


if __name__ == "__main__":
    unittest.main()
