import unittest

import numpy as np

from experiments.roi_ablation.roi_methods import (
    build_priority_map,
    generate_focus_chips,
    greedy_expand_context,
    merge_overlapping_boxes,
    overlap_only_chips,
    pack_rois,
    remap_packed_box,
    remap_packed_detections,
)
from tools.helpers.pipeline import merge_detections_nms


class RoiGeometryTests(unittest.TestCase):
    def test_merge_handles_nested_intersecting_and_transitive_boxes(self):
        boxes = [
            (0, 0, 20, 20),
            (5, 5, 10, 10),
            (15, 5, 30, 25),
            (29, 10, 40, 20),
            (50, 0, 60, 10),
        ]
        self.assertEqual(
            merge_overlapping_boxes(boxes),
            [(0, 0, 40, 25), (50, 0, 60, 10)],
        )

    def test_edge_touching_boxes_remain_distinct(self):
        self.assertEqual(
            merge_overlapping_boxes([(0, 0, 10, 10), (10, 0, 20, 10)]),
            [(0, 0, 10, 10), (10, 0, 20, 10)],
        )

    def test_context_expansion_respects_frame_obstacles_and_limits(self):
        expanded = greedy_expand_context(
            [(20, 20, 30, 30), (50, 20, 60, 30)],
            frame_hw=(100, 100),
            max_sizes_wh=[(50, 40), (50, 40)],
        )
        self.assertEqual(expanded, [(0, 5, 50, 45), (50, 5, 100, 45)])
        self.assertTrue(all(0 <= x1 < x2 <= 100 for x1, _, x2, _ in expanded))
        self.assertTrue(all(0 <= y1 < y2 <= 100 for _, y1, _, y2 in expanded))

    def test_context_expansion_rejects_bad_axis_order(self):
        with self.assertRaisesRegex(ValueError, "axis_order"):
            greedy_expand_context([(1, 1, 2, 2)], (4, 4), axis_order=("x", "x"))

    def test_overlap_only_baseline_clips_and_merges_only_overlaps(self):
        self.assertEqual(
            overlap_only_chips(
                [(-5, 0, 12, 12), (8, 8, 18, 18), (18, 8, 20, 18)],
                frame_hw=(20, 20),
            ),
            [(0, 0, 18, 18), (18, 8, 20, 18)],
        )

    def test_invalid_fully_outside_roi_is_explicit(self):
        with self.assertRaisesRegex(ValueError, "lies outside"):
            overlap_only_chips([(30, 30, 40, 40)], frame_hw=(20, 20))


class FocusChipTests(unittest.TestCase):
    def test_priority_map_uses_conservative_cells_and_ceil_dimensions(self):
        priority = build_priority_map([(15, 15, 17, 17)], (35, 33), cell_size=16)
        self.assertEqual(priority.shape, (3, 3))
        self.assertEqual(int(priority.sum()), 4)

    def test_empty_priority_map_produces_no_chips(self):
        result = generate_focus_chips(
            np.zeros((4, 4), dtype=np.float32),
            frame_hw=(64, 64),
            cell_size=16,
            min_chip_cells=2,
        )
        self.assertEqual(result.chips, ())
        self.assertEqual(result.component_count, 0)

    def test_single_focus_component_grows_to_minimum_size_and_covers_pixel(self):
        priority = np.zeros((8, 8), dtype=np.float32)
        priority[0, 0] = 1.0
        result = generate_focus_chips(
            priority,
            frame_hw=(128, 128),
            cell_size=16,
            threshold=0.5,
            dilation_size=1,
            min_chip_cells=3,
        )
        self.assertEqual(result.component_count, 1)
        self.assertEqual(result.chips, ((0, 0, 48, 48),))
        self.assertGreaterEqual(result.priority_map[0, 0], 1)

    def test_dilation_connects_components_before_minimum_chip_merging(self):
        priority = np.zeros((8, 8), dtype=np.uint8)
        priority[3, 2] = 1
        priority[3, 5] = 1
        result = generate_focus_chips(
            priority,
            frame_hw=(128, 128),
            cell_size=16,
            threshold=1,
            dilation_size=3,
            min_chip_cells=1,
        )
        self.assertEqual(result.component_count, 1)
        self.assertEqual(len(result.chips), 1)
        chip = result.chips[0]
        self.assertLessEqual(chip[0], 2 * 16)
        self.assertGreaterEqual(chip[2], 6 * 16)

    def test_chips_clip_to_odd_aspect_ratio_frame_and_remain_deterministic(self):
        priority = np.zeros((3, 6), dtype=np.float32)
        priority[0, 5] = 0.9
        first = generate_focus_chips(
            priority, (41, 91), cell_size=16, threshold=0.5,
            dilation_size=1, min_chip_cells=4,
        )
        second = generate_focus_chips(
            priority, (41, 91), cell_size=16, threshold=0.5,
            dilation_size=1, min_chip_cells=4,
        )
        self.assertEqual(first.chips, second.chips)
        x1, y1, x2, y2 = first.chips[0]
        self.assertEqual((x1, y1, x2, y2), (32, 0, 91, 41))
        self.assertGreaterEqual(x1, 0)
        self.assertLessEqual(x2, 91)
        self.assertGreaterEqual(y1, 0)
        self.assertLessEqual(y2, 41)

    def test_overlapping_minimum_chips_are_merged(self):
        priority = np.zeros((8, 8), dtype=np.float32)
        priority[3, 2] = 1
        priority[3, 5] = 1
        result = generate_focus_chips(
            priority, (128, 128), cell_size=16, threshold=1,
            dilation_size=1, min_chip_cells=4,
        )
        self.assertEqual(result.component_count, 2)
        self.assertEqual(len(result.chips), 1)

    def test_priority_pixels_are_covered_by_generated_chips(self):
        rois = [(2, 4, 18, 19), (52, 52, 63, 63)]
        priority = build_priority_map(rois, (64, 64), cell_size=8)
        result = generate_focus_chips(
            priority, (64, 64), cell_size=8, threshold=0.5,
            dilation_size=3, min_chip_cells=2,
        )
        for row, column in np.argwhere(priority > 0):
            x = int(column * 8)
            y = int(row * 8)
            self.assertTrue(any(
                chip[0] <= x < chip[2] and chip[1] <= y < chip[3]
                for chip in result.chips
            ))


class PaDPackingTests(unittest.TestCase):
    def test_empty_roi_set_requests_explicit_fallback(self):
        result = pack_rois(np.zeros((32, 32, 3), dtype=np.uint8), [], (16, 16))
        self.assertFalse(result.success)
        self.assertEqual(result.reason, "no_rois")

    def test_native_tiles_pack_without_resize_and_preserve_every_roi(self):
        image = np.arange(64 * 64 * 3, dtype=np.uint8).reshape((64, 64, 3))
        rois = [(4, 4, 12, 12), (48, 48, 56, 56)]
        result = pack_rois(image, rois, canvas_hw=(32, 32))
        self.assertTrue(result.success, result.reason)
        self.assertEqual(len(result.tiles), 2)
        self.assertEqual(result.unpacked_rois, ())
        self.assertEqual(result.metadata()["packing_input_hw"], [64, 64])
        self.assertTrue(all(
            tile["object_scale_xy"] == [1.0, 1.0]
            for tile in result.metadata()["tiles"]
        ))
        for tile in result.tiles:
            sx1, sy1, sx2, sy2 = tile.source_box
            dx1, dy1, dx2, dy2 = tile.destination_box
            self.assertEqual((sx2 - sx1, sy2 - sy1), (dx2 - dx1, dy2 - dy1))
            np.testing.assert_array_equal(
                result.canvas[dy1:dy2, dx1:dx2],
                image[sy1:sy2, sx1:sx2],
            )
            for index in tile.roi_indices:
                roi = result.input_rois[index]
                self.assertLessEqual(tile.source_box[0], roi[0])
                self.assertLessEqual(tile.source_box[1], roi[1])
                self.assertGreaterEqual(tile.source_box[2], roi[2])
                self.assertGreaterEqual(tile.source_box[3], roi[3])

    def test_overlap_is_merged_before_packing(self):
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        result = pack_rois(
            image, [(4, 4, 20, 20), (12, 12, 28, 28)], (32, 32)
        )
        self.assertTrue(result.success, result.reason)
        self.assertEqual(len(result.tiles), 1)
        self.assertEqual(result.tiles[0].roi_indices, (0, 1))

    def test_impossible_fit_falls_back_and_retains_unpacked_roi_records(self):
        image = np.zeros((64, 64), dtype=np.uint8)
        result = pack_rois(image, [(0, 0, 40, 40)], canvas_hw=(16, 16))
        self.assertFalse(result.success)
        self.assertEqual(result.reason, "roi_does_not_fit_canvas")
        self.assertEqual(result.unpacked_rois, ((0, 0, 40, 40),))

    def test_many_rois_fit_or_are_reported_without_loss(self):
        image = np.zeros((96, 96, 3), dtype=np.uint8)
        rois = [
            (2, 2, 8, 8), (20, 2, 26, 8), (38, 2, 44, 8),
            (2, 20, 8, 26), (20, 20, 26, 26), (38, 20, 44, 26),
            (2, 38, 8, 44), (20, 38, 26, 44), (38, 38, 44, 44),
        ]
        result = pack_rois(image, rois, canvas_hw=(48, 48))
        self.assertTrue(result.success, result.reason)
        assigned = sorted(
            index for tile in result.tiles for index in tile.roi_indices
        )
        self.assertEqual(assigned, list(range(len(rois))))

    def test_packed_detection_round_trip_and_seam_rejection(self):
        from experiments.roi_ablation.roi_methods import PackedTile

        tile = PackedTile(
            source_box=(10, 20, 30, 40),
            destination_box=(50, 60, 70, 80),
            roi_indices=(0,),
        )
        self.assertEqual(
            remap_packed_box((55, 65, 60, 70), tile, (100, 100), (200, 200)),
            (30, 50, 40, 60),
        )
        self.assertIsNone(
            remap_packed_box((65, 65, 75, 70), tile, (100, 100), (200, 200))
        )
        mapped, rejected = remap_packed_detections(
            [
                {"bbox": [55, 65, 60, 70], "class": "car"},
                {"bbox": [65, 65, 75, 70], "class": "car"},
            ],
            [tile],
            (100, 100),
            (200, 200),
        )
        self.assertEqual(mapped[0]["bbox"], [30, 50, 40, 60])
        self.assertEqual(rejected[0]["reason"], "not_contained_in_exactly_one_tile")

    def test_packed_detection_maps_from_reduced_canvas_through_input_plane(self):
        from experiments.roi_ablation.roi_methods import PackedTile

        tile = PackedTile(
            source_box=(80, 60, 120, 100),
            destination_box=(0, 0, 40, 40),
            roi_indices=(0,),
        )
        mapped, rejected = remap_packed_detections(
            [{"bbox": [10, 10, 20, 20], "class": "car", "confidence": 0.9}],
            [tile],
            model_hw=(320, 320),
            frame_hw=(640, 1280),
        )

        self.assertEqual(rejected, [])
        self.assertEqual(mapped[0]["bbox"], [360, 140, 400, 160])

    def test_remapped_predictions_use_existing_classwise_global_nms(self):
        from experiments.roi_ablation.roi_methods import PackedTile

        tiles = [
            PackedTile((0, 0, 50, 50), (0, 0, 50, 50), (0,)),
            PackedTile((5, 0, 55, 50), (50, 0, 100, 50), (1,)),
        ]
        mapped, rejected = remap_packed_detections(
            [
                {"bbox": [5, 5, 45, 45], "class": "car", "confidence": 0.9},
                {"bbox": [55, 5, 95, 45], "class": "car", "confidence": 0.8},
                {"bbox": [55, 5, 95, 45], "class": "bus", "confidence": 0.7},
            ],
            tiles,
            (100, 100),
            (100, 100),
        )
        self.assertEqual(rejected, [])
        self.assertEqual(len(merge_detections_nms(mapped, 0.5)), 2)

    def test_remap_conservatively_handles_non_square_resize_and_padding_offset(self):
        from experiments.roi_ablation.roi_methods import PackedTile

        tile = PackedTile(
            source_box=(9, 7, 29, 27),
            destination_box=(10, 20, 30, 40),
            roi_indices=(0,),
        )
        self.assertEqual(
            remap_packed_box((11, 21, 12, 22), tile, (40, 40), (41, 61)),
            (15, 8, 17, 10),
        )


if __name__ == "__main__":
    unittest.main()
