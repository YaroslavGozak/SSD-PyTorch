import unittest

import torch

from experiments.roi_ablation_ext.preprocessing_check import (
    LETTERBOX_FILL,
    decide,
    letterbox_boxes_to_original,
    letterbox_tensor,
    squash_tensor,
)


class LetterboxTests(unittest.TestCase):
    def test_1080p_geometry(self):
        image = torch.randint(0, 255, (3, 1080, 1920), dtype=torch.uint8)
        canvas, geometry = letterbox_tensor(image, 640)
        self.assertEqual(tuple(canvas.shape), (3, 384, 640))
        self.assertEqual(geometry["content_hw"], (360, 640))
        self.assertEqual((geometry["top"], geometry["left"]), (12, 0))
        # padding rows carry the grey fill, content rows do not
        self.assertTrue(torch.all(canvas[:, :12] == LETTERBOX_FILL))
        self.assertTrue(torch.all(canvas[:, -12:] == LETTERBOX_FILL))

    def test_padded_dims_are_stride_aligned(self):
        for h, w in [(1080, 1920), (480, 640), (1920, 1080), (500, 333)]:
            image = torch.zeros((3, h, w), dtype=torch.uint8)
            for long_side in (320, 640):
                canvas, _ = letterbox_tensor(image, long_side)
                self.assertEqual(canvas.shape[-1] % 32, 0)
                self.assertEqual(canvas.shape[-2] % 32, 0)

    def test_box_roundtrip(self):
        image = torch.zeros((3, 1080, 1920), dtype=torch.uint8)
        _, geometry = letterbox_tensor(image, 640)
        original = torch.tensor([[200.0, 300.0, 400.0, 700.0]])
        in_input = original.clone()
        in_input[:, [0, 2]] = in_input[:, [0, 2]] * geometry["scale_x"] + geometry["left"]
        in_input[:, [1, 3]] = in_input[:, [1, 3]] * geometry["scale_y"] + geometry["top"]
        back = letterbox_boxes_to_original(in_input, geometry, (1080, 1920))
        torch.testing.assert_close(back, original, atol=1e-3, rtol=0)

    def test_padding_area_boxes_are_clamped(self):
        image = torch.zeros((3, 1080, 1920), dtype=torch.uint8)
        _, geometry = letterbox_tensor(image, 640)
        boxes = torch.tensor([[-10.0, 0.0, 700.0, 5.0]])  # entirely inside the top pad
        back = letterbox_boxes_to_original(boxes, geometry, (1080, 1920))
        self.assertGreaterEqual(float(back.min()), 0.0)
        self.assertLessEqual(float(back[:, [0, 2]].max()), 1920.0)
        self.assertLessEqual(float(back[:, [1, 3]].max()), 1080.0)

    def test_squash_is_square(self):
        image = torch.zeros((3, 1080, 1920), dtype=torch.uint8)
        self.assertEqual(tuple(squash_tensor(image, 320).shape), (3, 320, 320))


def _summary(stretch_pooled, letterbox_pooled, stretch_seq, letterbox_seq):
    def entry(pooled, seq):
        return {"pooled": {"mAP50": pooled},
                "per_sequence": {k: {"mAP50": v} for k, v in seq.items()}}
    return {"stretch": entry(stretch_pooled, stretch_seq),
            "letterbox": entry(letterbox_pooled, letterbox_seq)}


class DecisionTests(unittest.TestCase):
    def test_keeps_stretch_on_tie(self):
        s = _summary(0.5, 0.505, {"a": 0.5, "b": 0.5}, {"a": 0.505, "b": 0.505})
        self.assertEqual(decide(s)["decision"], "stretch")

    def test_requires_every_sequence(self):
        s = _summary(0.5, 0.55, {"a": 0.5, "b": 0.5}, {"a": 0.6, "b": 0.505})
        self.assertEqual(decide(s)["decision"], "stretch")

    def test_letterbox_when_clearly_better_everywhere(self):
        s = _summary(0.5, 0.55, {"a": 0.5, "b": 0.5}, {"a": 0.55, "b": 0.55})
        self.assertEqual(decide(s)["decision"], "letterbox")


if __name__ == "__main__":
    unittest.main()
