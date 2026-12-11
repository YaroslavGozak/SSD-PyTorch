"""Controlled PaD packing and AutoFocus-style FocusChip geometry.

These utilities operate on half-open ``(x1, y1, x2, y2)`` rectangles. They
accept ROI proposals from any existing tracker; proposal generation and packing
are deliberately separate.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


Box = Tuple[int, int, int, int]
FrameHW = Tuple[int, int]


def _box(box: Sequence[float]) -> Box:
    if len(box) != 4:
        raise ValueError(f"Expected an xyxy box, got {box!r}")
    values = tuple(float(value) for value in box)
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"Box coordinates must be finite: {box!r}")
    result = (
        int(math.floor(values[0])),
        int(math.floor(values[1])),
        int(math.ceil(values[2])),
        int(math.ceil(values[3])),
    )
    if result[2] <= result[0] or result[3] <= result[1]:
        raise ValueError(f"Box must have positive area: {box!r}")
    return result


def _frame_hw(frame_hw: FrameHW) -> FrameHW:
    if len(frame_hw) != 2:
        raise ValueError(f"Expected frame shape (height, width), got {frame_hw!r}")
    height, width = map(int, frame_hw)
    if height <= 0 or width <= 0:
        raise ValueError(f"Frame dimensions must be positive: {frame_hw!r}")
    return height, width


def clip_box(box: Sequence[float], frame_hw: FrameHW) -> Box:
    """Clip a half-open xyxy box to a frame, rejecting empty results."""
    height, width = _frame_hw(frame_hw)
    x1, y1, x2, y2 = _box(box)
    clipped = (
        max(0, min(width, x1)),
        max(0, min(height, y1)),
        max(0, min(width, x2)),
        max(0, min(height, y2)),
    )
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
        raise ValueError(f"Box lies outside the frame: {box!r} in {frame_hw!r}")
    return clipped


def _overlaps(first: Box, second: Box) -> bool:
    return (
        max(first[0], second[0]) < min(first[2], second[2])
        and max(first[1], second[1]) < min(first[3], second[3])
    )


def _union(first: Box, second: Box) -> Box:
    return (
        min(first[0], second[0]),
        min(first[1], second[1]),
        max(first[2], second[2]),
        max(first[3], second[3]),
    )


def merge_overlapping_boxes(boxes: Sequence[Sequence[float]]) -> List[Box]:
    """Merge positive-area overlaps to their enclosing boxes until stable.

    Edge-touching boxes are not considered overlapping. Repeating after each
    union also catches new overlaps introduced by an enclosing rectangle.
    """
    work = [_box(box) for box in boxes]
    while True:
        merged = False
        for first_index in range(len(work)):
            for second_index in range(first_index + 1, len(work)):
                if _overlaps(work[first_index], work[second_index]):
                    combined = _union(work[first_index], work[second_index])
                    work = [
                        box for index, box in enumerate(work)
                        if index not in (first_index, second_index)
                    ]
                    work.append(combined)
                    merged = True
                    break
            if merged:
                break
        if not merged:
            return sorted(work, key=lambda box: (box[1], box[0], box[3], box[2]))


def _merge_with_members(boxes: Sequence[Box]) -> List[Tuple[Box, Tuple[int, ...]]]:
    work = [(box, (index,)) for index, box in enumerate(boxes)]
    while True:
        merged = False
        for first_index in range(len(work)):
            for second_index in range(first_index + 1, len(work)):
                if _overlaps(work[first_index][0], work[second_index][0]):
                    combined = _union(work[first_index][0], work[second_index][0])
                    members = tuple(sorted(
                        work[first_index][1] + work[second_index][1]
                    ))
                    work = [
                        item for index, item in enumerate(work)
                        if index not in (first_index, second_index)
                    ]
                    work.append((combined, members))
                    merged = True
                    break
            if merged:
                break
        if not merged:
            return sorted(work, key=lambda item: (
                item[0][1], item[0][0], item[0][3], item[0][2]
            ))


def _axis_expand(
    box: Box,
    others: Sequence[Box],
    frame_hw: FrameHW,
    max_size: int,
    axis: str,
) -> Box:
    height, width = frame_hw
    x1, y1, x2, y2 = box
    if axis == "x":
        lower, upper = 0, width
        for other in others:
            if max(y1, other[1]) >= min(y2, other[3]):
                continue
            if other[2] <= x1:
                lower = max(lower, other[2])
            elif other[0] >= x2:
                upper = min(upper, other[0])
        current_size = x2 - x1
        target_size = min(max(int(max_size), current_size), upper - lower)
        if target_size < current_size:
            raise ValueError("ROI boxes overlap and cannot be context-expanded safely")
        start = int(math.floor((x1 + x2 - target_size) / 2.0))
        start = max(lower, min(start, upper - target_size))
        return start, y1, start + target_size, y2

    lower, upper = 0, height
    for other in others:
        if max(x1, other[0]) >= min(x2, other[2]):
            continue
        if other[3] <= y1:
            lower = max(lower, other[3])
        elif other[1] >= y2:
            upper = min(upper, other[1])
    current_size = y2 - y1
    target_size = min(max(int(max_size), current_size), upper - lower)
    if target_size < current_size:
        raise ValueError("ROI boxes overlap and cannot be context-expanded safely")
    start = int(math.floor((y1 + y2 - target_size) / 2.0))
    start = max(lower, min(start, upper - target_size))
    return x1, start, x2, start + target_size


def greedy_expand_context(
    boxes: Sequence[Sequence[float]],
    frame_hw: FrameHW,
    max_sizes_wh: Optional[Sequence[Tuple[int, int]]] = None,
    axis_order: Tuple[str, str] = ("x", "y"),
) -> List[Box]:
    """Greedily expand boxes within per-box slot sizes and frame boundaries.

    Expansion takes place along one axis for all boxes, then the other axis.
    Other boxes are obstacles where their orthogonal intervals overlap. The
    maximum sizes come from the assigned packed-canvas slots, not a tuned
    padding parameter.
    """
    height, width = _frame_hw(frame_hw)
    normalized = [clip_box(box, (height, width)) for box in boxes]
    if len(axis_order) != 2 or set(axis_order) != {"x", "y"}:
        raise ValueError("axis_order must contain x and y exactly once")
    if max_sizes_wh is None:
        limits = [(width, height)] * len(normalized)
    else:
        if len(max_sizes_wh) != len(normalized):
            raise ValueError("max_sizes_wh must have one (width, height) per box")
        limits = []
        for max_width, max_height in max_sizes_wh:
            if max_width <= 0 or max_height <= 0:
                raise ValueError("Context slot dimensions must be positive")
            limits.append((int(max_width), int(max_height)))

    expanded = list(normalized)
    for axis in axis_order:
        for index in range(len(expanded)):
            expanded[index] = _axis_expand(
                box=expanded[index],
                others=expanded[:index] + expanded[index + 1:],
                frame_hw=(height, width),
                max_size=limits[index][0 if axis == "x" else 1],
                axis=axis,
            )
    for first_index, first in enumerate(expanded):
        for second in expanded[first_index + 1:]:
            if _overlaps(first, second):
                raise RuntimeError("Greedy context expansion produced overlapping ROIs")
    return expanded


def build_priority_map(
    rois: Sequence[Sequence[float]],
    frame_hw: FrameHW,
    cell_size: int = 16,
) -> np.ndarray:
    """Rasterize ROI proposals conservatively onto a cell-spaced priority map."""
    height, width = _frame_hw(frame_hw)
    if cell_size <= 0:
        raise ValueError("cell_size must be positive")
    rows = int(math.ceil(height / cell_size))
    columns = int(math.ceil(width / cell_size))
    priority = np.zeros((rows, columns), dtype=np.uint8)
    for roi in rois:
        x1, y1, x2, y2 = clip_box(roi, (height, width))
        cell_x1 = max(0, x1 // cell_size)
        cell_y1 = max(0, y1 // cell_size)
        cell_x2 = min(columns, int(math.ceil(x2 / cell_size)))
        cell_y2 = min(rows, int(math.ceil(y2 / cell_size)))
        priority[cell_y1:cell_y2, cell_x1:cell_x2] = 1
    return priority


def _fit_interval(start: int, end: int, minimum: int, bound: int) -> Tuple[int, int]:
    size = min(max(minimum, end - start), bound)
    center = (start + end) / 2.0
    new_start = int(math.floor(center - size / 2.0))
    new_start = max(0, min(new_start, bound - size))
    return new_start, new_start + size


@dataclass(frozen=True)
class FocusChipResult:
    priority_map: np.ndarray
    chips: Tuple[Box, ...]
    component_count: int
    dilated_pixel_count: int
    cell_size: int
    threshold: float
    dilation_size: int
    min_chip_cells: int


def generate_focus_chips(
    priority_map: np.ndarray,
    frame_hw: FrameHW,
    cell_size: int = 16,
    threshold: float = 0.5,
    dilation_size: int = 3,
    min_chip_cells: int = 16,
) -> FocusChipResult:
    """Generate chips from a probability/priority map using FocusChip steps.

    For controlled ablations the map may be rasterized from shared ROI
    proposals. That is not AutoFocus's learned FocusPixel predictor.
    """
    height, width = _frame_hw(frame_hw)
    values = np.asarray(priority_map)
    if values.ndim != 2 or not values.size:
        raise ValueError("priority_map must be a non-empty 2-D array")
    if cell_size <= 0:
        raise ValueError("cell_size must be positive")
    expected_shape = (
        int(math.ceil(height / cell_size)),
        int(math.ceil(width / cell_size)),
    )
    if cell_size <= 0 or values.shape != expected_shape:
        raise ValueError(
            f"priority_map shape {values.shape} does not match {expected_shape}"
        )
    if not math.isfinite(float(threshold)):
        raise ValueError("threshold must be finite")
    if dilation_size < 0 or min_chip_cells <= 0:
        raise ValueError("dilation_size must be non-negative and min_chip_cells positive")

    binary = (values >= threshold).astype(np.uint8)
    if dilation_size > 1:
        kernel = np.ones((dilation_size, dilation_size), dtype=np.uint8)
        binary = cv2.dilate(binary, kernel)
    dilated_count = int(np.count_nonzero(binary))
    if not dilated_count:
        return FocusChipResult(
            priority_map=binary,
            chips=(),
            component_count=0,
            dilated_pixel_count=0,
            cell_size=cell_size,
            threshold=float(threshold),
            dilation_size=dilation_size,
            min_chip_cells=min_chip_cells,
        )

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    map_height, map_width = binary.shape
    cell_boxes = []
    for component in range(1, component_count):
        x, y, component_width, component_height, _area = map(int, stats[component])
        x1, x2 = _fit_interval(x, x + component_width, min_chip_cells, map_width)
        y1, y2 = _fit_interval(y, y + component_height, min_chip_cells, map_height)
        cell_boxes.append((x1, y1, x2, y2))

    merged_cells = merge_overlapping_boxes(cell_boxes)
    chips = []
    for x1, y1, x2, y2 in merged_cells:
        chips.append((
            x1 * cell_size,
            y1 * cell_size,
            min(width, x2 * cell_size),
            min(height, y2 * cell_size),
        ))
    return FocusChipResult(
        priority_map=binary,
        chips=tuple(chips),
        component_count=component_count - 1,
        dilated_pixel_count=dilated_count,
        cell_size=cell_size,
        threshold=float(threshold),
        dilation_size=dilation_size,
        min_chip_cells=min_chip_cells,
    )


def overlap_only_chips(
    rois: Sequence[Sequence[float]],
    frame_hw: FrameHW,
) -> List[Box]:
    """Controlled baseline: merge only overlapping proposal rectangles."""
    height, width = _frame_hw(frame_hw)
    return merge_overlapping_boxes(
        [clip_box(roi, (height, width)) for roi in rois]
    )


@dataclass(frozen=True)
class PackedTile:
    source_box: Box
    destination_box: Box
    roi_indices: Tuple[int, ...]


@dataclass(frozen=True)
class PaDPackResult:
    success: bool
    canvas: Optional[np.ndarray]
    tiles: Tuple[PackedTile, ...]
    reason: str
    input_rois: Tuple[Box, ...]
    merged_rois: Tuple[Box, ...]
    unpacked_rois: Tuple[Box, ...]
    input_hw: FrameHW
    canvas_hw: FrameHW
    layout: str

    def metadata(self) -> Dict[str, object]:
        tile_details = []
        for tile in self.tiles:
            sx1, sy1, sx2, sy2 = tile.source_box
            dx1, dy1, dx2, dy2 = tile.destination_box
            proposal = tile.roi_indices
            proposal_box = (
                min(self.input_rois[index][0] for index in proposal),
                min(self.input_rois[index][1] for index in proposal),
                max(self.input_rois[index][2] for index in proposal),
                max(self.input_rois[index][3] for index in proposal),
            )
            tile_details.append({
                "source_box": list(tile.source_box),
                "destination_box": list(tile.destination_box),
                "source_hw": [sy2 - sy1, sx2 - sx1],
                "destination_hw": [dy2 - dy1, dx2 - dx1],
                "object_scale_xy": [
                    (dx2 - dx1) / (sx2 - sx1),
                    (dy2 - dy1) / (sy2 - sy1),
                ],
                "proposal_union_box": list(proposal_box),
                "context_padding_ltrb_pixels": [
                    proposal_box[0] - sx1,
                    proposal_box[1] - sy1,
                    sx2 - proposal_box[2],
                    sy2 - proposal_box[3],
                ],
                "roi_indices": list(tile.roi_indices),
            })
        return {
            "success": self.success,
            "reason": self.reason,
            "input_roi_count": len(self.input_rois),
            "merged_roi_count": len(self.merged_rois),
            "tile_count": len(self.tiles),
            "unpacked_rois": [list(box) for box in self.unpacked_rois],
            "packing_input_hw": list(self.input_hw),
            "canvas_hw": list(self.canvas_hw),
            "layout": self.layout,
            "tile_source_boxes": [list(tile.source_box) for tile in self.tiles],
            "tile_destination_boxes": [
                list(tile.destination_box) for tile in self.tiles
            ],
            "tile_roi_indices": [list(tile.roi_indices) for tile in self.tiles],
            "tiles": tile_details,
            "scale": 1.0,
        }


def _grid_slots(count: int, canvas_hw: FrameHW, columns: int) -> List[Box]:
    height, width = canvas_hw
    rows = int(math.ceil(count / columns))
    slots = []
    for row in range(rows):
        y1 = row * height // rows
        y2 = (row + 1) * height // rows
        for column in range(columns):
            if len(slots) == count:
                break
            x1 = column * width // columns
            x2 = (column + 1) * width // columns
            if x2 > x1 and y2 > y1:
                slots.append((x1, y1, x2, y2))
    return slots


def _assign_slots(
    items: Sequence[Tuple[Box, Tuple[int, ...]]],
    slots: Sequence[Box],
) -> Optional[Dict[int, Box]]:
    remaining = list(enumerate(slots))
    assignment = {}
    ordered = sorted(
        items,
        key=lambda item: (
            -((item[0][2] - item[0][0]) * (item[0][3] - item[0][1])),
            -max(item[0][2] - item[0][0], item[0][3] - item[0][1]),
            item[1],
        ),
    )
    for roi, members in ordered:
        roi_width, roi_height = roi[2] - roi[0], roi[3] - roi[1]
        fitting = [
            (slot_index, slot)
            for slot_index, slot in remaining
            if roi_width <= slot[2] - slot[0]
            and roi_height <= slot[3] - slot[1]
        ]
        if not fitting:
            return None
        slot_index, slot = min(
            fitting,
            key=lambda item: (
                (item[1][2] - item[1][0]) * (item[1][3] - item[1][1])
                - roi_width * roi_height,
                item[1][1],
                item[1][0],
            ),
        )
        assignment[members[0]] = slot
        remaining = [item for item in remaining if item[0] != slot_index]
    return assignment


def pack_rois(
    image: np.ndarray,
    rois: Sequence[Sequence[float]],
    canvas_hw: FrameHW,
    axis_order: Tuple[str, str] = ("x", "y"),
) -> PaDPackResult:
    """Pack native-resolution ROIs into a deterministic reduced canvas.

    This is a controlled PaD adaptation: equal grid slots are tried in a
    deterministic order, tiles are not resized, and a failed fit requests a
    full-frame fallback. The paper's Figure 5 layout details are not fully
    specified in text, so this function does not claim paper-faithful layout.
    """
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
        raise ValueError("image must be an HxW or HxWxC numpy array")
    source_hw = _frame_hw(image.shape[:2])
    target_hw = _frame_hw(canvas_hw)
    input_rois = tuple(clip_box(roi, source_hw) for roi in rois)
    if not input_rois:
        return PaDPackResult(
            False, None, (), "no_rois", (), (), (), source_hw, target_hw, "none"
        )
    merged = _merge_with_members(input_rois)
    merged_boxes = tuple(item[0] for item in merged)
    if len(merged_boxes) > target_hw[0] * target_hw[1]:
        return PaDPackResult(
            False, None, (), "more_rois_than_canvas_pixels",
            input_rois, merged_boxes, merged_boxes, source_hw, target_hw, "none",
        )

    candidates = []
    for columns in range(1, len(merged) + 1):
        slots = _grid_slots(len(merged), target_hw, columns)
        if len(slots) != len(merged):
            continue
        assignment = _assign_slots(merged, slots)
        if assignment is None:
            continue

        per_box_limits = []
        for _box, members in merged:
            slot = assignment[members[0]]
            per_box_limits.append((slot[2] - slot[0], slot[3] - slot[1]))
        try:
            expanded = greedy_expand_context(
                merged_boxes,
                source_hw,
                max_sizes_wh=per_box_limits,
                axis_order=axis_order,
            )
        except ValueError:
            continue
        if any(
            expanded[index][2] - expanded[index][0] > per_box_limits[index][0]
            or expanded[index][3] - expanded[index][1] > per_box_limits[index][1]
            for index in range(len(expanded))
        ):
            continue
        occupied = sum(
            (box[2] - box[0]) * (box[3] - box[1]) for box in expanded
        )
        candidates.append((occupied, -columns, assignment, expanded))

    if not candidates:
        return PaDPackResult(
            False, None, (), "roi_does_not_fit_canvas",
            input_rois, merged_boxes, merged_boxes, source_hw, target_hw, "none",
        )

    _occupied, negative_columns, assignment, expanded = max(
        candidates, key=lambda candidate: (candidate[0], candidate[1])
    )
    columns = -negative_columns
    channels = () if image.ndim == 2 else (image.shape[2],)
    canvas = np.zeros((*target_hw, *channels), dtype=image.dtype)
    tiles = []
    expanded_by_member = {
        members[0]: (box, members)
        for box, (_old_box, members) in zip(expanded, merged)
    }
    for member, slot in sorted(
        assignment.items(), key=lambda item: (item[1][1], item[1][0])
    ):
        source_box, members = expanded_by_member[member]
        x1, y1, x2, y2 = source_box
        slot_x1, slot_y1, slot_x2, slot_y2 = slot
        tile_width, tile_height = x2 - x1, y2 - y1
        destination_x1 = slot_x1 + (slot_x2 - slot_x1 - tile_width) // 2
        destination_y1 = slot_y1 + (slot_y2 - slot_y1 - tile_height) // 2
        destination = (
            destination_x1,
            destination_y1,
            destination_x1 + tile_width,
            destination_y1 + tile_height,
        )
        canvas[destination[1]:destination[3], destination[0]:destination[2]] = (
            image[y1:y2, x1:x2]
        )
        tiles.append(PackedTile(source_box, destination, members))

    return PaDPackResult(
        True, canvas, tuple(tiles), "", input_rois, merged_boxes, (),
        source_hw, target_hw,
        f"equal_grid_{columns}x{int(math.ceil(len(merged) / columns))}",
    )


def remap_packed_box(
    packed_box: Sequence[float],
    tile: PackedTile,
    model_hw: FrameHW,
    frame_hw: FrameHW,
) -> Optional[Box]:
    """Map a detection wholly inside one packed tile back to source-frame px.

    Detections crossing a tile seam are rejected; their index/reason should be
    retained by the caller rather than silently attributed to either source ROI.
    ``model_hw`` describes the un-packed source input plane, not the packed canvas.
    """
    model_height, model_width = _frame_hw(model_hw)
    frame_height, frame_width = _frame_hw(frame_hw)
    x1, y1, x2, y2 = _box(packed_box)
    dx1, dy1, dx2, dy2 = tile.destination_box
    if x1 < dx1 or y1 < dy1 or x2 > dx2 or y2 > dy2:
        return None
    sx1, sy1, _sx2, _sy2 = tile.source_box
    model_box = (
        sx1 + x1 - dx1,
        sy1 + y1 - dy1,
        sx1 + x2 - dx1,
        sy1 + y2 - dy1,
    )
    mapped = (
        int(math.floor(model_box[0] * frame_width / model_width)),
        int(math.floor(model_box[1] * frame_height / model_height)),
        int(math.ceil(model_box[2] * frame_width / model_width)),
        int(math.ceil(model_box[3] * frame_height / model_height)),
    )
    return clip_box(mapped, frame_hw)


def remap_packed_detections(
    detections: Sequence[Dict[str, object]],
    tiles: Sequence[PackedTile],
    model_hw: FrameHW,
    frame_hw: FrameHW,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Remap packed-canvas detections and return explicit rejected records."""
    mapped, rejected = [], []
    for index, detection in enumerate(detections):
        box = detection.get("bbox")
        if box is None:
            rejected.append({"index": index, "reason": "missing_bbox"})
            continue
        matches = [
            (tile_index, tile)
            for tile_index, tile in enumerate(tiles)
            if (
                box[0] >= tile.destination_box[0]
                and box[1] >= tile.destination_box[1]
                and box[2] <= tile.destination_box[2]
                and box[3] <= tile.destination_box[3]
            )
        ]
        if len(matches) != 1:
            rejected.append({
                "index": index,
                "reason": "not_contained_in_exactly_one_tile",
                "bbox": list(box),
            })
            continue
        tile_index, tile = matches[0]
        source_box = remap_packed_box(box, tile, model_hw, frame_hw)
        if source_box is None:
            rejected.append({
                "index": index,
                "reason": "outside_source_frame_after_mapping",
                "tile_index": tile_index,
                "bbox": list(box),
            })
            continue
        record = dict(detection)
        record["bbox"] = list(source_box)
        record["source_tile_index"] = tile_index
        mapped.append(record)
    return mapped, rejected
