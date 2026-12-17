"""Ignore-aware detection evaluation on top of the repo's ``compute_map``.

``compute_map`` matches each detection to its max-IoU GT, *including*
``difficult`` boxes. In crowded scenes an ignore region (a low-visibility
person next to a visible one) can then steal the detection that belongs to the
visible person and deflate recall. MOTChallenge/COCO order of operations is
used instead: real GT is matched first (with ``compute_map``'s own rule); only
a detection that stays unmatched and overlaps an ignore region at the same IoU
threshold is discarded. AP/recall are then computed by ``compute_map`` itself
on the surviving detections and the real GT only.

Formats follow ``tools.infer.compute_map`` / ``extract_gt_for_map``:
    detections[i] = {"person": [[x1, y1, x2, y2, score], ...]}
    gt[i]         = {"person": [[x1, y1, x2, y2], ...]}
    difficult[i]  = {"person": [0/1, ...]}     # 1 = ignore region
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from tools.infer import compute_map, get_iou

IOU_THRESHOLDS = tuple(float(t) for t in np.linspace(0.5, 0.95, 10))

# Class-less ignore regions (VisDrone tricycles/others/official ignored regions) belong to no scored
# class: they are stored under this key and discard unmatched detections of EVERY class. The key is
# never scored, because ignore regions only ever land in the ``ignore`` half of split_gt_and_ignore.
ANY_CLASS = "__any__"


def split_gt_and_ignore(gt: Dict[str, List], difficult: Dict[str, List]):
    """Split one frame's ``extract_gt_for_map`` output into (real, ignore)."""
    real: Dict[str, List] = {}
    ignore: Dict[str, List] = {}
    for label, boxes in gt.items():
        flags = difficult.get(label, [0] * len(boxes))
        for box, flag in zip(boxes, flags):
            (ignore if flag else real).setdefault(label, []).append(box)
    return real, ignore


def drop_detections_matching_ignore(
    detections: Dict[str, List],
    real_gt: Dict[str, List],
    ignore: Dict[str, List],
    iou_threshold: float,
):
    """Return (kept detections, number dropped) for one frame."""
    kept: Dict[str, List] = {}
    dropped = 0
    for label, dets in detections.items():
        gts = real_gt.get(label, [])
        ignores = list(ignore.get(label, [])) + list(ignore.get(ANY_CLASS, []))
        taken = [False] * len(gts)
        for det in sorted(dets, key=lambda d: -d[-1]):
            best_iou, best_index = -1.0, -1
            for index, gt_box in enumerate(gts):
                value = get_iou(det[:-1], gt_box)
                if value > best_iou:
                    best_iou, best_index = value, index
            if best_iou >= iou_threshold and not taken[best_index]:
                taken[best_index] = True
                kept.setdefault(label, []).append(det)
                continue
            if any(get_iou(det[:-1], box) >= iou_threshold for box in ignores):
                dropped += 1
                continue
            kept.setdefault(label, []).append(det)
    return kept, dropped


def evaluate_with_ignores(
    detections: Sequence[Dict[str, List]],
    gt: Sequence[Dict[str, List]],
    difficult: Sequence[Dict[str, List]],
    thresholds: Sequence[float] = IOU_THRESHOLDS,
    per_class: bool = False,
) -> Dict[str, float]:
    """mAP50, mAP50:95 and recall50 with MOT-style ignore handling.

    mAP is the mean over the classes that have scored GT in the evaluated slice (compute_map's
    rule). ``per_class=True`` also returns AP50 / AP50:95 / recall50 / GT count per class.
    """
    if not (len(detections) == len(gt) == len(difficult)):
        raise ValueError("detections, gt and difficult must have one entry per frame")
    real_all, ignore_all = zip(*(split_gt_and_ignore(g, d) for g, d in zip(gt, difficult)))
    real_difficult = [
        {label: [0] * len(boxes) for label, boxes in real.items()} for real in real_all
    ]
    if any(ANY_CLASS in real for real in real_all):
        raise ValueError("class-less ignore regions must be flagged as ignore, never scored")
    results: List[Tuple[float, float]] = []
    class_aps: List[Dict[str, float]] = []
    class_recall50: Dict[str, float] = {}
    dropped_at_50 = 0
    for threshold in thresholds:
        filtered = []
        for frame_dets, real, ignore in zip(detections, real_all, ignore_all):
            kept, dropped = drop_detections_matching_ignore(frame_dets, real, ignore, threshold)
            filtered.append(kept)
            if threshold == thresholds[0]:
                dropped_at_50 += dropped
        value = compute_map(
            filtered, list(real_all), iou_threshold=float(threshold), difficult=real_difficult
        )
        results.append((float(value[0]), float(value[2])))
        class_aps.append({k: float(v) for k, v in value[1].items()})
        if threshold == thresholds[0]:
            class_recall50 = {k: float(v) for k, v in value[3].items()}
    out = {
        "mAP50": results[0][0],
        "mAP50_95": float(np.mean([r[0] for r in results])),
        "recall50": results[0][1],
        "detections_ignored_at_50": dropped_at_50,
        "scored_gt": int(sum(len(b) for real in real_all for b in real.values())),
        "ignore_regions": int(sum(len(b) for ign in ignore_all for b in ign.values())),
    }
    if per_class:
        gt_counts: Dict[str, int] = {}
        for real in real_all:
            for label, boxes in real.items():
                gt_counts[label] = gt_counts.get(label, 0) + len(boxes)
        out["per_class"] = {
            label: {
                "gt": gt_counts[label],
                "AP50": class_aps[0][label],
                "AP50_95": float(np.mean([aps[label] for aps in class_aps])),
                "recall50": class_recall50[label],
            }
            for label in sorted(gt_counts)
        }
    return out


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def classify_detections(
    det_boxes: np.ndarray,
    det_scores: np.ndarray,
    gt_boxes: np.ndarray,
    gt_ignore_code: np.ndarray,
    iou_threshold: float = 0.5,
):
    """Greedy score-ordered matching: real GT first, then ignore regions.

    Returns (det_status, gt_found) where det_status[i] is 'tp', 'fp' or 'ignored'
    and gt_found marks scored GT matched by some detection. Mirrors the
    experiment's evaluator logic (real GT first, then drop leftover detections
    overlapping an ignore region), for display only.
    """
    real = gt_ignore_code == 0
    real_boxes, ignore_boxes = gt_boxes[real], gt_boxes[~real]
    found = np.zeros(len(real_boxes), dtype=bool)
    status: List[str] = ["fp"] * len(det_boxes)
    ious_real = _iou_matrix(det_boxes, real_boxes)
    ious_ignore = _iou_matrix(det_boxes, ignore_boxes)
    for i in np.argsort(-det_scores):
        if len(real_boxes):
            best = int(np.argmax(ious_real[i]))
            if ious_real[i, best] >= iou_threshold and not found[best]:
                found[best] = True
                status[i] = "tp"
                continue
        if len(ignore_boxes) and ious_ignore[i].max() >= iou_threshold:
            status[i] = "ignored"
    gt_found = np.zeros(len(gt_boxes), dtype=bool)
    gt_found[np.flatnonzero(real)] = found
    return status, gt_found
