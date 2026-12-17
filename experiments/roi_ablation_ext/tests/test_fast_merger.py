import random
import unittest

import torch

from experiments.cpu_pilot import run_pilot
from experiments.roi_ablation import stage02_runner as stage02
from experiments.roi_ablation_ext.fast_merger import (
    FastAffineCostMerger,
    fast_ca_decision,
)

COEF = {"K_ms": 13.7, "c_ms_per_pixel": 7.1e-5}


def _random_rois(rng, tensor_hw, count):
    h, w = tensor_hw
    rois = []
    for _ in range(count):
        bw, bh = rng.randint(8, w // 3), rng.randint(8, h // 3)
        x, y = rng.randint(0, w - bw), rng.randint(0, h - bh)
        rois.append([x, y, x + bw, y + bh])
    return rois


class FastMergerTests(unittest.TestCase):
    def test_context_restores_stage02(self):
        shape, pilot = stage02._effective_shape, stage02.run_pilot
        with fast_ca_decision():
            self.assertIsNot(stage02._effective_shape, shape)
            self.assertIs(stage02.run_pilot.AffineCostMerger, FastAffineCostMerger)
            self.assertIs(stage02.run_pilot._cost_ms, run_pilot._cost_ms)
        self.assertIs(stage02._effective_shape, shape)
        self.assertIs(stage02.run_pilot, pilot)
        self.assertFalse(run_pilot.AffineCostMerger is FastAffineCostMerger)

    def test_segments_match_reference_and_decisions_are_empty(self):
        rng = random.Random(7)
        for tensor_hw, frame_hw, grid in [((768, 1344), (756, 1344), 32), ((352, 640), (756, 1344), 32),
                                          ((1088, 1920), (1080, 1920), 32)]:
            tensor = torch.zeros(1, 3, *tensor_hw)
            for count in (1, 2, 5, 17, 40):
                rois = _random_rois(rng, tensor_hw, count)
                reference = run_pilot.AffineCostMerger(COEF)(
                    rois, effective_shape=stage02._effective_shape(tensor, frame_hw, grid))
                with fast_ca_decision():
                    merger = stage02.run_pilot.AffineCostMerger(COEF)
                    fast = merger(rois, effective_shape=stage02._effective_shape(tensor, frame_hw, grid))
                self.assertEqual(sorted(map(tuple, reference)), sorted(map(tuple, fast)))
                self.assertEqual(merger.decisions, [])


if __name__ == "__main__":
    unittest.main()
