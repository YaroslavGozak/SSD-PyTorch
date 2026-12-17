"""Fast decision path for the CA and FULL-TECH methods (the primary implementation in this study).

The frozen ``stage02_runner._process_method`` builds CA / FULL-TECH from
``run_pilot.AffineCostMerger(coefficients)`` (audit mode: every pair is re-scored at every merge
step and logged) and ``stage02_runner._effective_shape`` (NumPy ROI conversion + a tensor slice
per query). Both are pure bookkeeping and dominated the end-to-end latency of CA / FULL-TECH
(decision time grew roughly quadratically with the number of candidate ROIs).

``fast_ca_decision()`` swaps, for the duration of a ``with`` block and inside the fork only:
  * ``stage02._effective_shape``  -> closed-form ``fast_effective_shape`` (identical shapes,
    tests/test_fast_shape.py);
  * ``stage02.run_pilot``         -> a proxy whose ``AffineCostMerger`` always uses
    ``record_decisions=False`` (incremental max-gain queue, identical merges, tests below).
The frozen files are not edited. The merge decisions, segments, cost model and fallback rule
are unchanged; only the time spent deciding differs. In this mode ``cost_decisions`` is empty,
so ``cost_candidate_evaluations`` / ``positive_cost_candidate_evaluations`` read 0.
"""

from __future__ import annotations

from contextlib import contextmanager

from experiments.cpu_pilot import run_pilot
from experiments.roi_ablation import stage02_runner as stage02
from experiments.roi_ablation_ext.fast_shape import fast_effective_shape

IMPLEMENTATION = "fast_incremental_closed_form_shape_v1"


class FastAffineCostMerger(run_pilot.AffineCostMerger):
    """``AffineCostMerger`` pinned to incremental selection (no per-pair audit log)."""

    def __init__(self, coefficients, record_decisions=False):  # noqa: ARG002 - always False
        super().__init__(coefficients, record_decisions=False)


class _PilotProxy:
    """Looks like ``run_pilot`` to stage02 but exposes the fast merger."""

    AffineCostMerger = FastAffineCostMerger

    def __init__(self, base):
        self._base = base

    def __getattr__(self, name):
        return getattr(self._base, name)


def _fast_effective_shape(im_tensor, frame_hw, roi_grid):
    tensor_hw = tuple(map(int, im_tensor.shape[-2:]))
    frame_hw = tuple(map(int, frame_hw))
    return fast_effective_shape(tensor_hw, frame_hw, roi_grid)


@contextmanager
def fast_ca_decision():
    original_shape, original_pilot = stage02._effective_shape, stage02.run_pilot
    stage02._effective_shape = _fast_effective_shape
    stage02.run_pilot = _PilotProxy(original_pilot)
    try:
        yield
    finally:
        stage02._effective_shape = original_shape
        stage02.run_pilot = original_pilot
