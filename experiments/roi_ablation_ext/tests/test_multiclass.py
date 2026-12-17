import unittest

import torch

from dataset.visdrone_vid import PROJECT_CLASSES
from experiments.roi_ablation_ext.dataset_spec import (
    frame_gt_multiclass,
    frame_gt_person,
    get_spec,
)
from experiments.roi_ablation_ext.detector import DEFAULT_WEIGHTS, CocoPersonDetector
from experiments.roi_ablation_ext.evaluation import ANY_CLASS, evaluate_with_ignores
from experiments.roi_ablation_ext.profiles import PROFILE_SETS, VISDRONE_PROFILES

IDX2LABEL = dict(enumerate(PROJECT_CLASSES))


def _targets(boxes, labels, difficult, hw=(100, 200)):
    height, width = hw
    scale = torch.tensor([width, height, width, height], dtype=torch.float32)
    return {
        "bboxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4) / scale,
        "labels": torch.tensor(labels, dtype=torch.int64),
        "difficult": torch.tensor(difficult, dtype=torch.int64),
        "orig_size": hw,
    }


class FrameGtTests(unittest.TestCase):
    def test_multiclass_split_and_any_class_key(self):
        targets = _targets(
            [[0, 0, 20, 40], [30, 0, 60, 40], [70, 0, 100, 40], [110, 0, 150, 40]],
            [1, 3, 3, 0], [0, 0, 1, 1])
        gt, difficult, real = frame_gt_multiclass(targets, IDX2LABEL)
        self.assertEqual(set(gt), {"person", "car", ANY_CLASS})
        self.assertEqual(difficult["car"], [0, 1])
        self.assertEqual(difficult[ANY_CLASS], [1])
        self.assertEqual(set(real), {"person", "car"})
        self.assertEqual(len(real["car"]), 1)

    def test_class_less_scored_box_is_an_error(self):
        with self.assertRaises(ValueError):
            frame_gt_multiclass(_targets([[0, 0, 10, 10]], [0], [0]), IDX2LABEL)

    def test_person_gt_is_unchanged(self):
        targets = _targets([[0, 0, 20, 40], [30, 0, 60, 40]], [1, 1], [0, 1])
        gt, difficult, real = frame_gt_person(targets)
        self.assertEqual(set(gt), {"person"})
        self.assertEqual(difficult["person"], [0, 1])
        self.assertEqual(len(real["person"]), 1)


class EvaluationTests(unittest.TestCase):
    def test_class_less_ignore_region_drops_false_positives_of_any_class(self):
        gt = [{"person": [[0, 0, 10, 10]], ANY_CLASS: [[50, 50, 90, 90]]}]
        difficult = [{"person": [0], ANY_CLASS: [1]}]
        detections = [{
            "person": [[0, 0, 10, 10, 0.9]],
            "car": [[50, 50, 90, 90, 0.95]],
            "truck": [[50, 50, 90, 90, 0.8]],
        }]
        result = evaluate_with_ignores(detections, gt, difficult, per_class=True)
        self.assertEqual(result["detections_ignored_at_50"], 2)
        self.assertAlmostEqual(result["mAP50"], 1.0)
        self.assertEqual(set(result["per_class"]), {"person"})  # ANY_CLASS is never scored
        self.assertEqual(result["scored_gt"], 1)
        self.assertEqual(result["ignore_regions"], 1)

    def test_unmatched_detection_outside_ignore_still_counts(self):
        gt = [{"person": [[0, 0, 10, 10]], ANY_CLASS: [[50, 50, 90, 90]]}]
        difficult = [{"person": [0], ANY_CLASS: [1]}]
        detections = [{"person": [[0, 0, 10, 10, 0.5]], "car": [[20, 20, 30, 30, 0.9]]}]
        result = evaluate_with_ignores(detections, gt, difficult)
        self.assertEqual(result["detections_ignored_at_50"], 0)

    def test_per_class_metrics_and_class_isolation(self):
        gt = [{"person": [[0, 0, 10, 10]], "car": [[40, 40, 60, 60]]}]
        difficult = [{"person": [0], "car": [0]}]
        # the car detection has the person's class: no cross-class match
        detections = [{"person": [[0, 0, 10, 10, 0.9], [40, 40, 60, 60, 0.8]]}]
        result = evaluate_with_ignores(detections, gt, difficult, per_class=True)
        self.assertAlmostEqual(result["per_class"]["person"]["AP50"], 1.0)
        self.assertAlmostEqual(result["per_class"]["car"]["AP50"], 0.0)
        self.assertEqual(result["per_class"]["car"]["gt"], 1)
        self.assertAlmostEqual(result["mAP50"], 0.5)

    def test_person_only_results_do_not_depend_on_per_class(self):
        gt = [{"person": [[0, 0, 10, 10], [20, 0, 30, 10]]}]
        difficult = [{"person": [0, 1]}]
        detections = [{"person": [[0, 0, 10, 10, 0.9], [20, 0, 30, 10, 0.7], [60, 0, 70, 10, 0.4]]}]
        plain = evaluate_with_ignores(detections, gt, difficult)
        detailed = evaluate_with_ignores(detections, gt, difficult, per_class=True)
        self.assertNotIn("per_class", plain)
        self.assertEqual({k: v for k, v in detailed.items() if k != "per_class"}, plain)


class SpecAndProfileTests(unittest.TestCase):
    def test_specs(self):
        mot, vis = get_spec("mot17"), get_spec("visdrone")
        self.assertIsNone(mot.coco_to_label)
        self.assertFalse(mot.per_class_metrics)
        self.assertEqual(vis.coco_to_label, {0: 1, 1: 2, 2: 3, 3: 4, 5: 5, 7: 6})
        self.assertTrue(vis.per_class_metrics)
        self.assertEqual(vis.output_root.name, "visdrone")
        self.assertTrue(set(vis.calibration).isdisjoint(vis.evaluation))
        with self.assertRaises(ValueError):
            get_spec("nope")

    def test_visdrone_profiles_cover_native_input_and_canvases(self):
        self.assertEqual(sorted(VISDRONE_PROFILES), [640, 960, 1344])
        self.assertEqual(sorted(PROFILE_SETS), ["mot17", "visdrone"])
        for profile in VISDRONE_PROFILES.values():
            full_hw = {640: (352, 640), 960: (544, 960), 1344: (768, 1344)}[profile.long_side]
            self.assertIn(full_hw, profile.cost_shapes)
            self.assertEqual(len(profile.pad_canvases), 3)
            self.assertEqual(len(profile.methods), 12)
            self.assertEqual(profile.padding_grid[0], round(4 * profile.long_side / 320))


@unittest.skipUnless(DEFAULT_WEIGHTS.is_file(), "weights not present")
class DetectorMappingTests(unittest.TestCase):
    def test_default_is_person_only_and_mapping_selects_classes(self):
        torch.manual_seed(0)
        image = torch.rand(1, 3, 128, 192)
        person = CocoPersonDetector(DEFAULT_WEIGHTS, conf_threshold=0.001).eval()
        multi = CocoPersonDetector(
            DEFAULT_WEIGHTS, conf_threshold=0.001, coco_to_label={0: 1, 2: 3, 7: 6}).eval()
        with torch.inference_mode():
            _, out_person = person(image)
            _, out_multi = multi(image)
        self.assertTrue(set(out_person[0]["labels"].tolist()) <= {1})
        self.assertTrue(set(out_multi[0]["labels"].tolist()) <= {1, 3, 6})
        self.assertGreater(len(out_multi[0]["labels"]), len(out_person[0]["labels"]))

    def test_bad_mapping_is_rejected(self):
        with self.assertRaises(ValueError):
            CocoPersonDetector(DEFAULT_WEIGHTS, coco_to_label={4: 1})  # airplane is not a project class
        with self.assertRaises(ValueError):
            CocoPersonDetector(DEFAULT_WEIGHTS, coco_to_label={})


if __name__ == "__main__":
    unittest.main()
