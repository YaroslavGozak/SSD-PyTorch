import random
import unittest

import torch

from experiments.roi_ablation.stage02_runner import _effective_shape
from experiments.roi_ablation_ext.fast_shape import fast_effective_shape


class FastShapeTests(unittest.TestCase):
    def _compare(self, tensor_hw, frame_hw, grid, count, seed):
        tensor = torch.zeros(1, 3, *tensor_hw)
        reference = _effective_shape(tensor, frame_hw, grid)
        fast = fast_effective_shape(tensor_hw, frame_hw, grid)
        rng = random.Random(seed)
        height, width = tensor_hw
        rects = [[0, 0, width, height], [0, 0, 1, 1], [width - 1, height - 1, width, height],
                 [0, 0, width, 1], [0, 0, 1, height]]
        for _ in range(count):
            x1, y1 = rng.randrange(0, width), rng.randrange(0, height)
            w = max(1, int(rng.expovariate(1 / 60)))
            h = max(1, int(rng.expovariate(1 / 60)))
            rects.append([x1, y1, min(width, x1 + w), min(height, y1 + h)])
        for _ in range(count // 10):  # large rectangles
            x1, y1 = rng.randrange(0, width), rng.randrange(0, height)
            rects.append([x1, y1, rng.randrange(x1 + 1, width + 1), rng.randrange(y1 + 1, height + 1)])
        for rect in rects:
            self.assertEqual(reference(rect), fast(rect), (tensor_hw, frame_hw, rect))

    def test_matches_reference_visdrone_profiles(self):
        for tensor_hw in ((352, 640), (544, 960), (768, 1344)):
            self._compare(tensor_hw, (756, 1344), 32, 4000, seed=tensor_hw[1])

    def test_matches_reference_mot17_profiles(self):
        for tensor_hw, frame_hw in (((1088, 1920), (1080, 1920)), ((352, 640), (1080, 1920)),
                                    ((192, 320), (1080, 1920)), ((480, 640), (480, 640))):
            self._compare(tensor_hw, frame_hw, 32, 3000, seed=tensor_hw[1] + 7)

    def test_grid_one(self):
        self._compare((120, 200), (121, 203), 1, 1500, seed=3)


if __name__ == "__main__":
    unittest.main()
