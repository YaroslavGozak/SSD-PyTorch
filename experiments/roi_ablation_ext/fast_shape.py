"""Closed-form version of ``stage02_runner._effective_shape`` (no NumPy, no tensor slicing).

``AffineCostMerger`` only needs the (H, W) of the tensor that ``convert_crop_to_input_tensor``
would return for a model-space rectangle. That shape depends on coordinates only: the crop
is a *view* ``tensor[:, ty1:ty2, tx1:tx2]`` whose size is the ROI size rounded up to the
network stride and capped at the tensor size. This module repeats exactly that arithmetic so the
merger can price candidates without touching the tensor. It is verified to return identical
shapes (tests/test_fast_shape.py) and is NOT wired into any run by default.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence, Tuple


def _snapped_extent(start: int, end: int, bound: int, grid: int) -> int:
    size = max(1, end - start)
    target = int(math.ceil(size / grid)) * grid if grid > 1 else size
    return bound if target >= bound else target


def fast_effective_shape(
    tensor_hw: Tuple[int, int], frame_hw: Tuple[int, int], roi_grid: int
) -> Callable[[Sequence[int]], Tuple[int, int]]:
    """Same signature/result as ``stage02_runner._effective_shape(im_tensor, frame_hw, roi_grid)``."""
    tensor_h, tensor_w = int(tensor_hw[0]), int(tensor_hw[1])
    frame_h, frame_w = int(frame_hw[0]), int(frame_hw[1])
    # model space -> frame space (``_convert_rois_between_spaces``) ...
    to_frame_x, to_frame_y = frame_w / float(tensor_w), frame_h / float(tensor_h)
    # ... and frame space -> tensor space (``convert_crop_to_input_tensor``)
    to_tensor_x, to_tensor_y = tensor_w / float(frame_w), tensor_h / float(frame_h)
    floor, ceil = math.floor, math.ceil

    def effective_shape(model_rect: Sequence[int]) -> Tuple[int, int]:
        x1, y1, x2, y2 = (float(int(v)) for v in model_rect)
        fx1 = max(0, min(frame_w - 1, int(floor(x1 * to_frame_x))))
        fy1 = max(0, min(frame_h - 1, int(floor(y1 * to_frame_y))))
        fx2 = max(0, min(frame_w, int(ceil(x2 * to_frame_x))))
        fy2 = max(0, min(frame_h, int(ceil(y2 * to_frame_y))))
        if fx2 <= fx1 or fy2 <= fy1:
            raise ValueError("empty ROI")  # the reference path drops such ROIs before this point
        tx1 = max(0, min(tensor_w - 1, int(floor(fx1 * to_tensor_x))))
        ty1 = max(0, min(tensor_h - 1, int(floor(fy1 * to_tensor_y))))
        tx2 = max(tx1 + 1, min(tensor_w, int(ceil(fx2 * to_tensor_x))))
        ty2 = max(ty1 + 1, min(tensor_h, int(ceil(fy2 * to_tensor_y))))
        return (_snapped_extent(ty1, ty2, tensor_h, roi_grid),
                _snapped_extent(tx1, tx2, tensor_w, roi_grid))

    return effective_shape
