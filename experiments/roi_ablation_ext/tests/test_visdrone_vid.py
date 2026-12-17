import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from dataset.visdrone_vid import (
    CALIBRATION_SEQUENCES,
    EVALUATION_SEQUENCES,
    LABEL_OF_NAME,
    GtPolicy,
    VisDroneVidDataset,
    load_sequence_frames,
)


class PolicyTests(unittest.TestCase):
    def test_classification(self):
        policy = GtPolicy()
        self.assertEqual(policy.classify(1, 1, 0), "")           # pedestrian
        self.assertEqual(policy.classify(5, 1, 1), "")           # van is scored (as car)
        self.assertEqual(policy.classify(4, 1, 2), "low_visibility")
        self.assertEqual(policy.classify(7, 1, 0), "distractor_class")   # tricycle
        self.assertEqual(policy.classify(11, 1, 0), "distractor_class")  # others
        self.assertEqual(policy.classify(0, 0, 0), "not_considered")     # ignored region
        self.assertEqual(policy.classify(4, 0, 0), "not_considered")     # score flag 0
        self.assertIsNone(policy.classify(99, 1, 0))

    def test_splits_are_disjoint(self):
        self.assertFalse(set(CALIBRATION_SEQUENCES) & set(EVALUATION_SEQUENCES))


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        seq = root / "sequences" / "uavX"
        seq.mkdir(parents=True)
        for i in (1, 2):
            Image.new("RGB", (200, 100), (10 * i, 0, 0)).save(seq / f"{i:07d}.jpg")
        (root / "annotations").mkdir()
        rows = [
            "1,1,10,10,20,40,1,1,0,0",     # pedestrian
            "1,2,50,20,30,20,1,4,0,1",     # car
            "1,3,90,10,20,20,1,7,0,0",     # tricycle -> ignore
            "1,4,0,0,50,50,0,0,0,0",       # ignored region
            "1,5,180,80,60,60,1,10,1,0",   # motor, clipped at the frame edge
            "2,1,12,10,20,40,1,1,0,2",     # heavy occlusion -> ignore
        ]
        (root / "annotations" / "uavX.txt").write_text("\n".join(rows) + "\n")
        self.root = root

    def tearDown(self):
        self.tmp.cleanup()

    def test_load_sequence_frames(self):
        info, frames, stats = load_sequence_frames(self.root, "uavX", GtPolicy())
        self.assertEqual((info["width"], info["height"], info["length"]), (200, 100, 2))
        self.assertEqual(stats["gt_scored"], 3)
        self.assertEqual(stats["ignore_distractor_class"], 1)
        self.assertEqual(stats["ignore_not_considered"], 1)
        self.assertEqual(stats["ignore_low_visibility"], 1)
        self.assertEqual(stats["clipped"], 1)
        first = {g[5]: g for g in frames[0]["gt"]}
        self.assertEqual(first[1][4:8:3], [0, LABEL_OF_NAME["person"]])
        self.assertEqual(first[2][7], LABEL_OF_NAME["car"])
        self.assertEqual(first[5][7], LABEL_OF_NAME["motorcycle"])
        self.assertEqual(first[5][2], 200.0)  # clipped to frame width
        self.assertEqual(first[3][4:8:3], [1, 0])  # tricycle: ignore, no class
        self.assertEqual(frames[1]["gt"][0][4], 2)  # low visibility keeps its class
        self.assertEqual(frames[1]["gt"][0][7], LABEL_OF_NAME["person"])

    def test_downscaled_frames_scale_gt(self):
        small = self.root / "small"
        (small / "sequences" / "uavX").mkdir(parents=True)
        for i in (1, 2):
            Image.new("RGB", (100, 50)).save(small / "sequences" / "uavX" / f"{i:07d}.png")
        info, frames, stats = load_sequence_frames(
            self.root, "uavX", GtPolicy(), image_root=small, target_size=(100, 50))
        self.assertEqual((info["width"], info["height"], info["scale"]), (100, 50, [0.5, 0.5]))
        pedestrian = {g[5]: g for g in frames[0]["gt"]}[1]
        self.assertEqual(pedestrian[:4], [5.0, 5.0, 15.0, 25.0])
        self.assertEqual(frames[0]["image"], "sequences/uavX/0000001.png")
        with self.assertRaises(ValueError):  # wrong declared size
            load_sequence_frames(self.root, "uavX", GtPolicy(), image_root=small, target_size=(200, 100))

    def test_dataset_item_has_labels(self):
        info, frames, _ = load_sequence_frames(self.root, "uavX", GtPolicy())
        manifest = self.root / "frames.jsonl"
        with manifest.open("w") as stream:
            for f in frames:
                stream.write(json.dumps({
                    "video_id": "uavX", "frame_index": f["frame_index"], "image": f["image"],
                    "width": 200, "height": 100, "fps": 30.0, "split": "calibration",
                    "camera": "static", "gt": f["gt"]}) + "\n")
        dataset = VisDroneVidDataset(manifest, self.root, 160, splits=["calibration"])
        tensor, targets, _ = dataset[0]
        self.assertEqual(tuple(tensor.shape), (3, 96, 160))
        self.assertEqual(sorted(targets["labels"].tolist()), [0, 0, 1, 3, 4])
        self.assertEqual(int((targets["ignore_code"] == 0).sum()), 3)
        self.assertEqual(dataset.classes[3], "car")


if __name__ == "__main__":
    unittest.main()
