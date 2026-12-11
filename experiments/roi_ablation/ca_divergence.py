"""Audit FULL-TECH fallback and analyze CA/OVERLAP divergence on frozen Stage 02 runs."""

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from experiments.cpu_pilot import run_pilot
from experiments.roi_ablation import pair_eval_subset, stage02_runner as stage02
from tools.helpers.pipeline import extract_gt_for_map


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "outputs" / "roi_ablation" / "02_ca_divergence"
MANIFEST_ROOT = ROOT / "experiments" / "roi_ablation" / "subsets"
MODEL_RUNS = {
    "roi_ssd_mobilenet": {
        "root": ROOT / "outputs" / "roi_ablation" / "02_ca_speedup",
        "pair_manifest": MANIFEST_ROOT / "ca_pair_eval_800.json",
        "pair_run": "evaluation_subset_ca_pair_eval_800",
    },
    "yolo26n": {
        "root": ROOT / "outputs" / "roi_ablation" / "02_yolo26n",
        "pair_manifest": MANIFEST_ROOT / "yolo26n_ca_pair_eval.json",
        "pair_run": None,
    },
}
COMPARE_METHODS = ("FULL", "NONE", "OVERLAP", "FCG", "CA", "FULL-TECH")
REPEATED_METHODS = ("CA", "OVERLAP")
DEFAULT_REPEATS = 5


def _method_log_path(run_dir, method):
    return Path(run_dir) / f"{method.lower().replace('-', '_')}_frames.jsonl"


def _canonical_segments(segments):
    return tuple(sorted(tuple(map(int, segment)) for segment in segments))


def _segments_differ(first, second):
    return _canonical_segments(first) != _canonical_segments(second)


def _positive_area_intersection(first, second):
    return (
        min(first[2], second[2]) > max(first[0], second[0])
        and min(first[3], second[3]) > max(first[1], second[1])
    )


def _union_hull(segments):
    if not segments:
        return None
    return [
        min(int(segment[0]) for segment in segments),
        min(int(segment[1]) for segment in segments),
        max(int(segment[2]) for segment in segments),
        max(int(segment[3]) for segment in segments),
    ]


def _is_close(first, second, *, rel_tol=1e-9, abs_tol=1e-10):
    return math.isclose(float(first), float(second), rel_tol=rel_tol, abs_tol=abs_tol)


def _validate_full_frame_fallback(frame, full_row, forced_reason, coefficients):
    """Raise if a logged FULL-TECH fallback did not use cached full-frame results."""
    reason = str(frame.get("fallback_reason", ""))
    adaptive = reason == "cost_prefers_full_frame"
    if forced_reason:
        if reason != forced_reason:
            raise ValueError(
                f"{frame.get('frame_id')}: forced fallback reason {reason!r} "
                f"does not match cache reason {forced_reason!r}"
            )
    elif adaptive:
        segment_cost = frame.get("segment_cost_ms")
        if segment_cost is None:
            raise ValueError(f"{frame.get('frame_id')}: adaptive fallback lacks segment cost")
        model_h, model_w = map(int, full_row["model_input_hw"])
        full_cost = run_pilot._cost_ms((model_h, model_w), coefficients)
        if float(segment_cost) + 1e-9 < full_cost:
            raise ValueError(
                f"{frame.get('frame_id')}: adaptive FULL chosen below full-frame cost"
            )
    else:
        raise ValueError(
            f"{frame.get('frame_id')}: expected a full-frame fallback, got {reason!r}"
        )

    frame_h, frame_w = map(int, full_row["frame_hw"])
    tensor_h, tensor_w = map(int, full_row["model_input_hw"])
    expected = {
        "detections": full_row["detections"],
        "segments_used_xyxy": [[0, 0, frame_w, frame_h]],
        "method_segments_xyxy": [],
        "method_segment_count": 0,
        "detector_calls": 1,
        "executed_network_forwards": 0,
        "tensor_shapes_hw": [[tensor_h, tensor_w]],
        "tensor_pixels": tensor_h * tensor_w,
        "packing_s": 0.0,
        "preprocessing_s": 0.0,
    }
    for key, value in expected.items():
        if frame.get(key) != value:
            raise ValueError(
                f"{frame.get('frame_id')}: FULL-TECH fallback field {key!r} "
                f"does not match the cached full-frame result"
            )
    for key in ("inference_s", "postprocess_s"):
        if not _is_close(frame[key], full_row[key]):
            raise ValueError(
                f"{frame.get('frame_id')}: fallback {key} differs from full cache"
            )
    formation = float(frame["roi_formation_s"])
    if not math.isfinite(formation) or formation < 0:
        raise ValueError(f"{frame.get('frame_id')}: invalid formation/decision time")
    component_total = sum(
        float(frame[key])
        for key in (
            "roi_formation_s",
            "packing_s",
            "preprocessing_s",
            "inference_s",
            "postprocess_s",
        )
    )
    if float(frame["total_latency_s"]) + 1e-9 < component_total:
        raise ValueError(
            f"{frame.get('frame_id')}: total latency omits recorded component time"
        )
    return "adaptive" if adaptive else "forced"


def _read_log_aligned(path, source_rows, roi_rows):
    rows = stage02._read_jsonl(path)
    if len(rows) != len(source_rows):
        raise ValueError(f"{path}: expected {len(source_rows)} rows, got {len(rows)}")
    for order, (row, source, roi) in enumerate(zip(rows, source_rows, roi_rows)):
        if (
            row.get("frame_id") != stage02._frame_id(source)
            or int(row.get("frame_order_index", -1))
            != int(source.get("frame_order_index", order))
            or row.get("roi_input_hash") != roi.get("roi_input_hash")
        ):
            raise ValueError(f"{path}: frame/ROI alignment failed at row {order}")
    return rows


def _read_subset_log(path, source_rows, roi_by_id, expected_ids):
    rows = stage02._read_jsonl(path)
    if len(rows) != len(expected_ids) or {row.get("frame_id") for row in rows} != expected_ids:
        raise ValueError(f"{path}: subset log frame IDs differ from the frozen manifest")
    source_by_id = {stage02._frame_id(row): row for row in source_rows}
    source_order = {
        stage02._frame_id(row): order for order, row in enumerate(source_rows)
    }
    expected_order = sorted(expected_ids, key=source_order.__getitem__)
    if [row.get("frame_id") for row in rows] != expected_order:
        raise ValueError(f"{path}: subset frame order differs from the frozen manifest")
    for row in rows:
        frame_id = row["frame_id"]
        if (
            frame_id not in source_by_id
            or int(row.get("frame_order_index", -1)) != source_order[frame_id]
            or row.get("roi_input_hash") != roi_by_id[frame_id]["roi_input_hash"]
        ):
            raise ValueError(f"{path}: subset frame identity mismatch at {frame_id}")
    return rows


def _pair_manifest(model_name, run, source_rows, roi_rows, ca_rows, cache_metadata):
    ca_path = _method_log_path(run["root"] / "evaluation", "CA")
    document = pair_eval_subset.load_subset_document(
        run["pair_manifest"],
        source_rows,
        cache_metadata["source_manifest_sha256"],
        tracker_roi_cache_sha256=cache_metadata["tracker_roi_cache_sha256"],
        ca_frames_sha256=stage02._sha256(ca_path),
        expected_model=model_name,
    )
    frame_ids = {frame["frame_id"] for frame in document["frames"]}
    ca_pair_ids = {
        row["frame_id"] for row in ca_rows
        if int(row.get("cost_candidate_evaluations", 0)) > 0
    }
    if frame_ids != ca_pair_ids:
        raise ValueError(f"{model_name}: pair manifest differs from the frozen CA log")
    return document, frame_ids


def _divergent_frames(source_rows, roi_rows, ca_rows, overlap_rows, pair_ids):
    differences = []
    for order, (source, roi, ca, overlap) in enumerate(
        zip(source_rows, roi_rows, ca_rows, overlap_rows)
    ):
        ca_segments = ca["segments_used_xyxy"]
        overlap_segments = overlap["segments_used_xyxy"]
        ca_method_segments = ca["method_segments_xyxy"]
        overlap_method_segments = overlap["method_segments_xyxy"]
        method_geometry_differs = _segments_differ(
            ca_method_segments, overlap_method_segments
        )
        used_geometry_differs = _segments_differ(ca_segments, overlap_segments)
        if not method_geometry_differs and not used_geometry_differs:
            continue
        same_count = len(ca_method_segments) == len(overlap_method_segments)
        overlap_hull = _union_hull(overlap_segments)
        hull_match = (
            len(ca_segments) == 1
            and overlap_hull is not None
            and _canonical_segments(ca_segments) == (tuple(overlap_hull),)
        )
        overlap_method_hull = _union_hull(overlap_method_segments)
        method_hull_match = (
            len(ca_method_segments) == 1
            and overlap_method_hull is not None
            and _canonical_segments(ca_method_segments) == (tuple(overlap_method_hull),)
        )
        pairwise_disjoint = not any(
            _positive_area_intersection(
                overlap_method_segments[i], overlap_method_segments[j]
            )
            for i in range(len(overlap_method_segments))
            for j in range(i + 1, len(overlap_method_segments))
        )
        differences.append({
            "frame_order_index": order,
            "frame_id": stage02._frame_id(source),
            "video_id": str(source["video_id"]),
            "frame_index": int(source["frame_index"]),
            "candidate_roi_count": int(roi["candidate_roi_count"]),
            "cost_candidate_evaluations": int(ca["cost_candidate_evaluations"]),
            "positive_cost_candidate_evaluations": int(
                ca["positive_cost_candidate_evaluations"]
            ),
            "pair_eval_frame": stage02._frame_id(source) in pair_ids,
            "forced_fallback": bool(roi["forced_full_frame"]),
            "difference_type": "count" if not same_count else "geometry",
            "method_geometry_differs": method_geometry_differs,
            "used_crop_geometry_differs": used_geometry_differs,
            "ca_segment_count": len(ca_method_segments),
            "overlap_segment_count": len(overlap_method_segments),
            "ca_segments_xyxy": ca_segments,
            "overlap_segments_xyxy": overlap_segments,
            "ca_equals_overlap_hull": hull_match,
            "overlap_method_components_pairwise_disjoint": pairwise_disjoint,
            "ca_method_segments_xyxy": ca_method_segments,
            "overlap_method_segments_xyxy": overlap_method_segments,
            "ca_method_equals_overlap_hull": method_hull_match,
            "roi_input_hash": roi["roi_input_hash"],
        })
    return differences


def _make_manifest(model_name, run, source_sha, cache_metadata, ca_path, overlap_path,
                   source_rows, pair_document, differences):
    ids = [row["frame_id"] for row in differences]
    return {
        "schema_version": 1,
        "subset_id": f"ca_divergence_{model_name}",
        "model": model_name,
        "selection_rule": (
            "All source frames where the order-independent canonical sets of "
            "method_segments_xyxy (emitted method geometry) or "
            "segments_used_xyxy (snapped inference crops) differ between the "
            "frozen full-stream CA and OVERLAP logs."
        ),
        "source_run": str(run["root"].relative_to(ROOT)),
        "source_manifest_sha256": source_sha,
        "full_detection_cache_sha256": cache_metadata["full_detection_cache_sha256"],
        "tracker_roi_cache_sha256": cache_metadata["tracker_roi_cache_sha256"],
        "pair_eval_manifest": str(run["pair_manifest"].relative_to(ROOT)),
        "pair_eval_subset_id": pair_document["subset_id"],
        "ca_frames_sha256": stage02._sha256(ca_path),
        "overlap_frames_sha256": stage02._sha256(overlap_path),
        "source_frame_count": len(source_rows),
        "pair_evaluation_frame_count": int(pair_document["frame_count"]),
        "divergent_frame_count": len(differences),
        "held_out_divergent_frame_count": sum(
            row.get("data_split") == "held_out" for row in differences
        ),
        "calibration_divergent_frame_count": sum(
            row.get("data_split") == "calibration" for row in differences
        ),
        "divergent_share_of_source": (
            len(differences) / len(source_rows) if source_rows else 0.0
        ),
        "divergent_share_of_pair_eval": (
            len(differences) / int(pair_document["frame_count"])
            if pair_document["frame_count"] else 0.0
        ),
        "frame_ids_sha256": hashlib.sha256(
            ("\n".join(ids) + ("\n" if ids else "")).encode("utf-8")
        ).hexdigest(),
        "frames": differences,
    }


def _write_manifest_immutable(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != document:
            raise FileExistsError(f"Refusing to replace different manifest: {path}")
        return
    stage02._write_json_exclusive(path, document)


def _candidate_accounting(ca_rows, pair_ids):
    pair_rows = [row for row in ca_rows if row["frame_id"] in pair_ids]
    evaluations = sum(int(row.get("cost_candidate_evaluations", 0)) for row in pair_rows)
    positive = sum(
        int(row.get("positive_cost_candidate_evaluations", 0)) for row in pair_rows
    )
    rejected = evaluations - positive
    if rejected < 0:
        raise ValueError("Positive cost candidates exceed total candidate evaluations")
    return {
        "pair_evaluation_frames": len(pair_rows),
        "candidate_evaluations": evaluations,
        "positive_gain_candidate_evaluations": positive,
        "nonpositive_gain_candidate_evaluations": rejected,
        "frames_with_nonpositive_gain_candidates": sum(
            int(
                int(row.get("cost_candidate_evaluations", 0))
                > int(row.get("positive_cost_candidate_evaluations", 0))
            )
            for row in pair_rows
        ),
    }


def _audit_fulltech_scope(scope, ids, ca_by_id, ft_by_id, full_by_id, roi_by_id,
                          coefficients, model_input_hw):
    counts = {
        "scope": scope,
        "frames": len(ids),
        "adaptive_full_fallbacks": 0,
        "forced_fallbacks": 0,
        "forced_no_segments": 0,
        "forced_periodic_keyframe": 0,
        "segmented_routes": 0,
        "unexpected_fallbacks": 0,
        "fallback_validation_passes": 0,
        "cost_decision_checks": 0,
        "ca_fulltech_detection_mismatches": 0,
        "ca_fulltech_tensor_area_mismatches": 0,
        "fallback_tensor_pixels_sum": 0,
        "fulltech_tensor_pixels_sum": 0,
        "formation_s_sum": 0.0,
        "formation_s_median": 0.0,
        "formation_s_p95": 0.0,
    }
    formation = []
    adaptive_ids = []
    forced_ids = []
    for frame_id in ids:
        frame = ft_by_id[frame_id]
        ca = ca_by_id[frame_id]
        full = full_by_id[frame_id]
        roi = roi_by_id[frame_id]
        reason = str(frame.get("fallback_reason", ""))
        forced_reason = str(roi.get("forced_fallback_reason", ""))
        timing_keys = (
            "roi_formation_s",
            "packing_s",
            "preprocessing_s",
            "inference_s",
            "postprocess_s",
            "total_latency_s",
        )
        timing_values = [float(frame[key]) for key in timing_keys]
        if any(not math.isfinite(value) or value < 0 for value in timing_values):
            raise ValueError(f"{frame_id}: invalid FULL-TECH timing component")
        if timing_values[-1] + 1e-9 < sum(timing_values[:-1]):
            raise ValueError(
                f"{frame_id}: measured total latency omits FULL-TECH component time"
            )
        if reason == "cost_prefers_full_frame":
            counts["adaptive_full_fallbacks"] += 1
            adaptive_ids.append(frame_id)
        elif forced_reason:
            counts["forced_fallbacks"] += 1
            forced_ids.append(frame_id)
            if forced_reason == "no_segments":
                counts["forced_no_segments"] += 1
            elif forced_reason == "periodic_keyframe":
                counts["forced_periodic_keyframe"] += 1
        elif not reason:
            counts["segmented_routes"] += 1
        else:
            counts["unexpected_fallbacks"] += 1
            raise ValueError(f"{frame_id}: unexpected FULL-TECH fallback reason {reason!r}")

        model_h, model_w = map(int, model_input_hw)
        full_cost = run_pilot._cost_ms((model_h, model_w), coefficients)
        segment_cost = frame.get("segment_cost_ms")
        if not forced_reason:
            if segment_cost is None:
                raise ValueError(f"{frame_id}: non-forced FULL-TECH row lacks predicted cost")
            should_fallback = float(segment_cost) >= full_cost
            actual_fallback = reason == "cost_prefers_full_frame"
            if should_fallback != actual_fallback:
                raise ValueError(f"{frame_id}: FULL-TECH cost decision does not match costs")
            counts["cost_decision_checks"] += 1
        if forced_reason or reason == "cost_prefers_full_frame":
            _validate_full_frame_fallback(frame, full, forced_reason, coefficients)
            counts["fallback_validation_passes"] += 1
            counts["fallback_tensor_pixels_sum"] += int(frame["tensor_pixels"])
        counts["fulltech_tensor_pixels_sum"] += int(frame["tensor_pixels"])
        counts["ca_fulltech_detection_mismatches"] += int(
            frame["detections"] != ca["detections"]
        )
        counts["ca_fulltech_tensor_area_mismatches"] += int(
            int(frame["tensor_pixels"]) != int(ca["tensor_pixels"])
        )
        formation.append(float(frame["roi_formation_s"]))
    if formation:
        counts["formation_s_sum"] = sum(formation)
        counts["formation_s_median"] = float(np.median(formation))
        counts["formation_s_p95"] = float(np.percentile(formation, 95))
    counts["expected_full_frame_cost_ms_per_frame"] = run_pilot._cost_ms(
        model_input_hw, coefficients
    )
    return counts, {"adaptive_frame_ids": adaptive_ids, "forced_frame_ids": forced_ids}


def _write_csv(path, rows, columns):
    path = Path(path)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _audit_fulltech(run, model_name, source_rows, full_rows, roi_rows, ca_rows,
                    ft_rows, pair_ids, pair_run_rows, coefficients, model_input_hw,
                    output_dir):
    maps = [
        {row["frame_id"]: row for row in rows}
        for rows in (full_rows, roi_rows, ca_rows, ft_rows)
    ]
    full_by_id, roi_by_id, ca_by_id, ft_by_id = maps
    scopes = [("all_source_frames", set(full_by_id)), ("pair_eval_frames", pair_ids)]
    results = []
    detail = {}
    for scope, ids in scopes:
        counts, examples = _audit_fulltech_scope(
            scope,
            sorted(ids, key=lambda frame_id: int(full_by_id[frame_id]["frame_order_index"])),
            ca_by_id,
            ft_by_id,
            full_by_id,
            roi_by_id,
            coefficients,
            model_input_hw,
        )
        results.append(counts)
        detail[scope] = examples
    if pair_run_rows is not None:
        pair_ca = _read_subset_log(
            _method_log_path(run["root"] / run["pair_run"], "CA"),
            source_rows,
            roi_by_id,
            pair_ids,
        )
        pair_ft = _read_subset_log(
            _method_log_path(run["root"] / run["pair_run"], "FULL-TECH"),
            source_rows,
            roi_by_id,
            pair_ids,
        )
        pair_ca_by_id = {row["frame_id"]: row for row in pair_ca}
        pair_ft_by_id = {row["frame_id"]: row for row in pair_ft}
        pair_counts, examples = _audit_fulltech_scope(
            "pair_eval_rerun",
            [row["frame_id"] for row in pair_ft],
            pair_ca_by_id,
            pair_ft_by_id,
            full_by_id,
            roi_by_id,
            coefficients,
            model_input_hw,
        )
        results.append(pair_counts)
        detail["pair_eval_rerun"] = examples
        if len(pair_ft) != len(pair_ids):
            raise ValueError("SSD 800-frame FULL-TECH rerun count does not match manifest")
    _write_csv(
        Path(output_dir) / "fulltech_audit.csv",
        results,
        list(results[0].keys()),
    )
    stage02._write_json_exclusive(Path(output_dir) / "fulltech_audit.json", {
        "model": model_name,
        "cost_coefficients": coefficients,
        "scopes": detail,
        "summary": results,
    })


def _map_geometry(detections):
    return stage02._map_predictions(detections)


def _box_iou(first, second):
    x1 = max(float(first[0]), float(second[0]))
    y1 = max(float(first[1]), float(second[1]))
    x2 = min(float(first[2]), float(second[2]))
    y2 = min(float(first[3]), float(second[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(first[2]) - float(first[0])) * max(
        0.0, float(first[3]) - float(first[1])
    )
    area_b = max(0.0, float(second[2]) - float(second[0])) * max(
        0.0, float(second[3]) - float(second[1])
    )
    return intersection / (area_a + area_b - intersection + 1e-6)


def _frame_quality(gt, difficult, detections, threshold=0.5):
    """Confidence-ordered per-frame IoU50 counts, used only to choose examples."""
    true_positive = false_positive = ignored = 0
    false_negative = 0
    labels = set(gt)
    labels.update(str(detection["class"]) for detection in detections)
    for label in labels:
        gt_boxes = gt.get(label, [])
        diff_flags = difficult.get(label, [False] * len(gt_boxes))
        matched = [False] * len(gt_boxes)
        predictions = sorted(
            (
                detection for detection in detections
                if str(detection["class"]) == str(label)
            ),
            key=lambda detection: -float(detection["confidence"]),
        )
        for detection in predictions:
            ious = [_box_iou(detection["bbox"], box) for box in gt_boxes]
            best = int(np.argmax(ious)) if ious else -1
            if best >= 0 and ious[best] >= threshold:
                if best < len(diff_flags) and diff_flags[best]:
                    ignored += 1
                elif not matched[best]:
                    true_positive += 1
                    matched[best] = True
                else:
                    false_positive += 1
            else:
                false_positive += 1
        false_negative += sum(
            int(not matched[index] and not (index < len(diff_flags) and diff_flags[index]))
            for index in range(len(gt_boxes))
        )
    return {
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "ignored_detections": ignored,
        "diagnostic_score": true_positive - false_positive,
    }


def _draw_box(image, box, color, label=None, width=2):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, width)
    if label:
        cv2.putText(
            image, label, (x1, max(18, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
        )


def _write_comparison_visual(path, image_path, frame, ca_record, overlap_record,
                             gt, ca_quality, overlap_quality):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read divergence image: {image_path}")
    panels = []
    for title, record, quality, segment_color in (
        ("CA", ca_record, ca_quality, (0, 165, 255)),
        ("OVERLAP", overlap_record, overlap_quality, (255, 128, 0)),
    ):
        panel = image.copy()
        for segment in record["method_segments_xyxy"]:
            _draw_box(panel, segment, segment_color, width=3)
        for label, boxes in gt.items():
            diff = record.get("_difficult", {}).get(label, [])
            for index, box in enumerate(boxes):
                if index < len(diff) and diff[index]:
                    continue
                _draw_box(panel, box, (0, 200, 0), width=2)
        for detection in record["detections"]:
            _draw_box(panel, detection["bbox"], (0, 255, 255), width=2)
        header = panel[:60, :].copy()
        cv2.rectangle(header, (0, 0), (panel.shape[1], 60), (20, 20, 20), -1)
        panel[:60, :] = cv2.addWeighted(header, 0.78, panel[:60, :], 0.22, 0)
        cv2.putText(
            panel,
            f"{title}: segments={record['method_segment_count']} "
            f"TP={quality['tp']} FP={quality['fp']} FN={quality['fn']}",
            (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
            cv2.LINE_AA,
        )
        for x, color, label in (
            (12, segment_color, "generated segments"),
            (170, (0, 200, 0), "ground truth"),
            (305, (0, 255, 255), "detections"),
        ):
            cv2.rectangle(panel, (x, 39), (x + 12, 51), color, -1)
            cv2.putText(
                panel, label, (x + 18, 50), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, (255, 255, 255), 1, cv2.LINE_AA,
            )
        panels.append(panel)
    canvas = np.concatenate(panels, axis=1)
    cv2.putText(
        canvas, frame["frame_id"], (12, canvas.shape[0] - 18),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA,
    )
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"Could not write divergence visualization: {path}")


def _summarize_methods(model_name, differences, source_rows, full_cache, method_logs,
                       targets_by_id, difficult_by_id,
                       coefficients, pilot_keys, image_paths, output_dir):
    ids = [frame["frame_id"] for frame in differences]
    full_by_id = {row["frame_id"]: row for row in full_cache}
    source_by_id = {stage02._frame_id(row): row for row in source_rows}
    logs_by_method = {
        method: {row["frame_id"]: row for row in rows}
        for method, rows in method_logs.items()
    }
    heldout_ids = [
        frame_id for frame_id in ids
        if (
            str(source_by_id[frame_id]["video_id"]),
            int(source_by_id[frame_id]["frame_index"]),
        ) not in pilot_keys
    ]
    evaluation_slices = [("all_divergent", ids)]
    if heldout_ids and len(heldout_ids) != len(ids):
        evaluation_slices.append(("held_out_final_candidate", heldout_ids))
    comparison = []
    frame_quality = {}
    for slice_name, slice_ids in evaluation_slices:
        for method in COMPARE_METHODS:
            records = [logs_by_method[method][frame_id] for frame_id in slice_ids]
            predictions = [_map_geometry(row["detections"]) for row in records]
            targets = [targets_by_id[frame_id] for frame_id in slice_ids]
            difficult = [difficult_by_id[frame_id] for frame_id in slice_ids]
            quality = stage02._evaluate_predictions(predictions, targets, difficult)
            latencies = [float(row["total_latency_s"]) for row in records]
            total_latency = sum(latencies)
            full_pixels = sum(
                int(full_by_id[frame_id]["model_input_hw"][0])
                * int(full_by_id[frame_id]["model_input_hw"][1])
                for frame_id in slice_ids
            )
            tensor_pixels = sum(int(row["tensor_pixels"]) for row in records)
            predicted_selected = sum(
                run_pilot._cost_ms(shape, coefficients)
                for row in records
                for shape in row["tensor_shapes_hw"]
            )
            full_cost_total = sum(
                run_pilot._cost_ms(full_by_id[frame_id]["model_input_hw"], coefficients)
                for frame_id in slice_ids
            )
            candidate_cost = sum(
                float(row["segment_cost_ms"])
                if row.get("segment_cost_ms") is not None
                else sum(
                    run_pilot._cost_ms(shape, coefficients)
                    for shape in row["tensor_shapes_hw"]
                )
                for row in records
            )
            comparison.append({
                "model": model_name,
                "evaluation_slice": slice_name,
                "method": method,
                "frames": len(slice_ids),
                "held_out_frames": len(slice_ids) if slice_name != "all_divergent" else len(heldout_ids),
                "mAP50_percent": quality["mAP50"] * 100,
                "mAP50_95_percent": quality["mAP50_95"] * 100,
                "conditional_FPS": len(slice_ids) / total_latency if total_latency else None,
                "median_latency_ms": float(np.median(latencies)) * 1000,
                "p95_latency_ms": float(np.percentile(latencies, 95)) * 1000,
                "tensor_area_ratio": tensor_pixels / full_pixels,
                "tensor_pixels": tensor_pixels,
                "mean_method_segments": float(np.mean(
                    [int(row["method_segment_count"]) for row in records]
                )),
                "detector_calls": sum(int(row["detector_calls"]) for row in records),
                "executed_network_forwards": sum(
                    int(row["executed_network_forwards"]) for row in records
                ),
                "roi_formation_ms": sum(
                    float(row["roi_formation_s"]) for row in records
                ) * 1000,
                "packing_ms": sum(float(row["packing_s"]) for row in records) * 1000,
                "preprocessing_ms": sum(
                    float(row["preprocessing_s"]) for row in records
                ) * 1000,
                "measured_inference_ms": sum(
                    float(row["inference_s"]) for row in records
                ) * 1000,
                "measured_total_latency_ms": total_latency * 1000,
                "predicted_selected_tensor_cost_ms": predicted_selected,
                "predicted_segment_candidate_cost_ms": candidate_cost,
                "predicted_full_frame_cost_ms": full_cost_total,
            })
    _write_csv(
        Path(output_dir) / "method_comparison.csv",
        comparison,
        list(comparison[0].keys()),
    )

    if not ids:
        return
    differences_by_id = {row["frame_id"]: row for row in differences}
    for frame_id in ids:
        ca_record = logs_by_method["CA"][frame_id]
        overlap_record = logs_by_method["OVERLAP"][frame_id]
        ca_quality = _frame_quality(
            targets_by_id[frame_id], difficult_by_id[frame_id],
            ca_record["detections"],
        )
        overlap_quality = _frame_quality(
            targets_by_id[frame_id], difficult_by_id[frame_id],
            overlap_record["detections"],
        )
        difference = differences_by_id[frame_id]
        difference.update({
            "ca_tp_iou50_diagnostic": ca_quality["tp"],
            "ca_fp_iou50_diagnostic": ca_quality["fp"],
            "ca_fn_iou50_diagnostic": ca_quality["fn"],
            "overlap_tp_iou50_diagnostic": overlap_quality["tp"],
            "overlap_fp_iou50_diagnostic": overlap_quality["fp"],
            "overlap_fn_iou50_diagnostic": overlap_quality["fn"],
            "ca_minus_overlap_diagnostic_score": (
                ca_quality["diagnostic_score"] - overlap_quality["diagnostic_score"]
            ),
        })
        frame_quality[frame_id] = (ca_quality, overlap_quality)
    visual_ids = heldout_ids or ids
    ordered = sorted(
        visual_ids,
        key=lambda frame_id: (
            differences_by_id[frame_id]["ca_minus_overlap_diagnostic_score"],
            frame_id,
        ),
    )
    chosen = []
    for frame_id in (ordered[-1], ordered[0]):
        if frame_id not in chosen:
            chosen.append(frame_id)
    for frame_id in chosen:
        ca_record = dict(logs_by_method["CA"][frame_id])
        overlap_record = dict(logs_by_method["OVERLAP"][frame_id])
        ca_record["_difficult"] = difficult_by_id[frame_id]
        overlap_record["_difficult"] = difficult_by_id[frame_id]
        safe_id = frame_id.replace(":", "_")
        _write_comparison_visual(
            Path(output_dir) / "visualizations" / f"ca_vs_overlap_{safe_id}.jpg",
            image_paths[frame_id],
            differences_by_id[frame_id],
            ca_record,
            overlap_record,
            targets_by_id[frame_id],
            frame_quality[frame_id][0],
            frame_quality[frame_id][1],
        )


def _collect_targets(dataset, config, rows, roi_rows, full_rows, target_ids):
    selected = [
        (order, row, full_rows[order], roi_rows[order])
        for order, row in enumerate(rows)
        if stage02._frame_id(row) in target_ids
    ]
    indices = stage02._manifest_dataset_indices(
        dataset, config, [item[1] for item in selected]
    )
    loader = DataLoader(Subset(dataset, indices), batch_size=1, shuffle=False, num_workers=0)
    targets_by_id = {}
    difficult_by_id = {}
    image_paths = {}
    dataset_root = run_pilot._dataset_root(config)
    for batch, (_order, source, _full, _roi) in zip(loader, selected):
        image_tensor, target_batch, batch_path = batch
        del image_tensor
        frame_h, frame_w = map(int, _full["frame_hw"])
        gt, difficult = extract_gt_for_map(
            target_batch, dataset.idx2label, frame_w, frame_h
        )
        frame_id = stage02._frame_id(source)
        targets_by_id[frame_id] = gt
        difficult_by_id[frame_id] = difficult
        path = Path(stage02._batch_image_path(batch))
        if not path.is_absolute():
            path = dataset_root / path
        if not path.is_file():
            path = dataset_root / Path(source["image"])
        image_paths[frame_id] = path
    if set(targets_by_id) != target_ids:
        raise ValueError("Dataset did not provide GT for every divergent frame")
    return targets_by_id, difficult_by_id, image_paths, dataset_root


def _run_repeated_timing(model_name, profile, model, dataset, config, source_rows,
                         full_rows, roi_rows, differences, coefficients, nms_iou,
                         pilot_keys, output_dir, repeats):
    ids = {frame["frame_id"] for frame in differences}
    selected = [
        (row, full_rows[order], roi_rows[order])
        for order, row in enumerate(source_rows)
        if stage02._frame_id(row) in ids
    ]
    indices = stage02._manifest_dataset_indices(
        dataset, config, [item[0] for item in selected]
    )
    loader = DataLoader(Subset(dataset, indices), batch_size=1, shuffle=False, num_workers=0)
    stage02._warm_model(model, profile)
    baseline_by_method = {
        method: {
            row["frame_id"]: row
            for row in stage02._read_jsonl(
                _method_log_path(MODEL_RUNS[model_name]["root"] / "evaluation", method)
            )
        }
        for method in REPEATED_METHODS
    }
    repeat_records = []
    output_path = Path(output_dir) / "repeated_frames.jsonl"
    with output_path.open("x", encoding="utf-8") as stream:
        for repeat in range(1, repeats + 1):
            method_order = REPEATED_METHODS if repeat % 2 else tuple(reversed(REPEATED_METHODS))
            for method in method_order:
                run_frame_records = []
                baseline_by_id = baseline_by_method[method]
                with torch.inference_mode():
                    for batch, (source, full_row, roi_row) in zip(loader, selected):
                        image_tensor, _target_batch, _filename = batch
                        start = time.perf_counter()
                        result = stage02._process_method(
                            method,
                            model,
                            dataset.idx2label,
                            image_tensor,
                            full_row,
                            roi_row,
                            coefficients,
                            nms_iou,
                            model_name=model_name,
                        )
                        wall_s = time.perf_counter() - start
                        component_s = sum(
                            float(result[key])
                            for key in (
                                "roi_formation_s",
                                "packing_s",
                                "preprocessing_s",
                                "inference_s",
                                "postprocess_s",
                            )
                        )
                        total_s = max(wall_s, component_s)
                        frame_id = stage02._frame_id(source)
                        data_split = (
                            "calibration"
                            if (
                                str(source["video_id"]),
                                int(source["frame_index"]),
                            ) in pilot_keys
                            else "held_out"
                        )
                        baseline = baseline_by_id[frame_id]
                        stable_detection = result["detections"] == baseline["detections"]
                        stable_segments = (
                            _canonical_segments(result["segments_used_xyxy"])
                            == _canonical_segments(baseline["segments_used_xyxy"])
                        )
                        predicted_ms = sum(
                            run_pilot._cost_ms(shape, coefficients)
                            for shape in result["tensor_shapes_hw"]
                        )
                        record = {
                            "repeat": repeat,
                            "method_order": "|".join(method_order),
                            "method": method,
                            "data_split": data_split,
                            "frame_order_index": int(full_row["frame_order_index"]),
                            "frame_id": frame_id,
                            "roi_input_hash": roi_row["roi_input_hash"],
                            "candidate_roi_count": int(roi_row["candidate_roi_count"]),
                            "detections": result["detections"],
                            "segments_used_xyxy": result["segments_used_xyxy"],
                            "method_segments_xyxy": result["method_segments_xyxy"],
                            "tensor_shapes_hw": result["tensor_shapes_hw"],
                            "tensor_pixels": int(result["tensor_pixels"]),
                            "detector_calls": int(result["detector_calls"]),
                            "executed_network_forwards": int(
                                result["executed_network_forwards"]
                            ),
                            "fallback_reason": result["fallback_reason"],
                            "roi_formation_s": float(result["roi_formation_s"]),
                            "packing_s": float(result["packing_s"]),
                            "preprocessing_s": float(result["preprocessing_s"]),
                            "inference_s": float(result["inference_s"]),
                            "postprocess_s": float(result["postprocess_s"]),
                            "method_wall_s": wall_s,
                            "total_latency_s": total_s,
                            "predicted_selected_cost_ms": predicted_ms,
                            "cost_candidate_evaluations": len(result["cost_decisions"]),
                            "positive_gain_candidates": sum(
                                bool(item["merged"]) for item in result["cost_decisions"]
                            ),
                            "stable_to_frozen_detection_log": stable_detection,
                            "stable_segments_to_frozen_geometry": stable_segments,
                        }
                        stream.write(json.dumps(stage02.clean(record), allow_nan=False) + "\n")
                        run_frame_records.append(record)
                timing_slices = [("all_divergent", run_frame_records)]
                held_out_records = [
                    record for record in run_frame_records
                    if record["data_split"] == "held_out"
                ]
                if held_out_records and len(held_out_records) != len(run_frame_records):
                    timing_slices.append(("held_out_final_candidate", held_out_records))
                for slice_name, slice_records in timing_slices:
                    latencies = [
                        float(record["total_latency_s"]) for record in slice_records
                    ]
                    total_s = sum(latencies)
                    repeat_records.append({
                        "repeat": repeat,
                        "evaluation_slice": slice_name,
                        "method": method,
                        "method_order": "|".join(method_order),
                        "frames": len(slice_records),
                        "conditional_FPS": len(slice_records) / total_s if total_s else None,
                        "total_latency_s": total_s,
                        "median_latency_ms": float(np.median(latencies)) * 1000,
                        "p95_latency_ms": float(np.percentile(latencies, 95)) * 1000,
                        "mean_roi_formation_ms": statistics.mean(
                            float(record["roi_formation_s"]) for record in slice_records
                        ) * 1000,
                        "mean_inference_ms": statistics.mean(
                            float(record["inference_s"]) for record in slice_records
                        ) * 1000,
                        "frozen_detection_matches": sum(
                            bool(record["stable_to_frozen_detection_log"])
                            for record in slice_records
                        ),
                        "frozen_geometry_matches": sum(
                            bool(record["stable_segments_to_frozen_geometry"])
                            for record in slice_records
                        ),
                    })
                print(
                    f"{model_name}: repeat {repeat}/{repeats} {method}, "
                    f"{len(run_frame_records)} divergence frames",
                    flush=True,
                )
    _write_csv(
        Path(output_dir) / "timing_repeat_summary.csv",
        repeat_records,
        list(repeat_records[0].keys()) if repeat_records else ["repeat", "method"],
    )


def _frame_comparison_rows(differences):
    return [
        {
            **{
                key: value for key, value in row.items()
                if not isinstance(value, (list, dict, tuple))
            },
            "ca_segments_xyxy": json.dumps(row["ca_segments_xyxy"]),
            "overlap_segments_xyxy": json.dumps(row["overlap_segments_xyxy"]),
        }
        for row in differences
    ]


def _process_model(model_name, repeats):
    run = MODEL_RUNS[model_name]
    source_rows, pilot_rows, _final_rows, provenance, profile = stage02._load_inputs(
        run["root"], require_profile=True, model_name=model_name
    )
    full_rows, roi_rows, cache_metadata = stage02._load_caches(
        run["root"], "full", model_name
    )
    if len(source_rows) != len(full_rows):
        raise ValueError(f"{model_name}: expected a full-stream cache for all source rows")
    ca_path = _method_log_path(run["root"] / "evaluation", "CA")
    overlap_path = _method_log_path(run["root"] / "evaluation", "OVERLAP")
    ca_rows = _read_log_aligned(ca_path, source_rows, roi_rows)
    overlap_rows = _read_log_aligned(overlap_path, source_rows, roi_rows)
    fulltech_rows = _read_log_aligned(
        _method_log_path(run["root"] / "evaluation", "FULL-TECH"),
        source_rows,
        roi_rows,
    )
    method_logs = {
        method: _read_log_aligned(
            _method_log_path(run["root"] / "evaluation", method),
            source_rows,
            roi_rows,
        )
        for method in COMPARE_METHODS
    }
    pair_document, pair_ids = _pair_manifest(
        model_name, run, source_rows, roi_rows, ca_rows, cache_metadata
    )
    differences = _divergent_frames(
        source_rows, roi_rows, ca_rows, overlap_rows, pair_ids
    )
    if any(not row["pair_eval_frame"] for row in differences):
        raise ValueError(f"{model_name}: divergence found outside CA pair-evaluation frames")
    pilot_keys = {
        (str(row["video_id"]), int(row["frame_index"])) for row in pilot_rows
    }
    heldout_divergence_count = sum(
        (str(row["video_id"]), int(row["frame_index"])) not in pilot_keys
        for row in differences
    )
    for row in differences:
        row["data_split"] = (
            "calibration"
            if (str(row["video_id"]), int(row["frame_index"])) in pilot_keys
            else "held_out"
        )
    model_input_hw = tuple(map(int, full_rows[0]["model_input_hw"]))
    coefficients = {
        "K_ms": float(profile["K_ms"]),
        "c_ms_per_pixel": float(profile["c_ms_per_pixel"]),
    }
    manifest = _make_manifest(
        model_name,
        run,
        provenance["source_manifest_sha256"],
        cache_metadata,
        ca_path,
        overlap_path,
        source_rows,
        pair_document,
        differences,
    )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    final_dir = OUTPUT_ROOT / model_name
    if final_dir.exists():
        raise FileExistsError(f"Refusing to overwrite divergence output: {final_dir}")
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{model_name}_", dir=OUTPUT_ROOT))
    try:
        stage02._write_json_exclusive(temp_dir / "run_config.json", {
            "model": model_name,
            "source_manifest_sha256": provenance["source_manifest_sha256"],
            "full_detection_cache_sha256": cache_metadata["full_detection_cache_sha256"],
            "tracker_roi_cache_sha256": cache_metadata["tracker_roi_cache_sha256"],
            "ca_frames_sha256": stage02._sha256(ca_path),
            "overlap_frames_sha256": stage02._sha256(overlap_path),
            "pair_eval_subset_id": pair_document["subset_id"],
            "pair_eval_frames": len(pair_ids),
            "divergence_frames": len(differences),
            "held_out_divergence_frames": heldout_divergence_count,
            "calibration_divergence_frames": len(differences) - heldout_divergence_count,
            "timing_repeats": repeats if differences else 0,
            "cost_coefficients": coefficients,
            "full_frame_model_input_hw": model_input_hw,
        })
        stage02._write_json_exclusive(temp_dir / "ca_divergence_manifest.json", manifest)
        pair_run_rows = None
        if run["pair_run"]:
            pair_run_rows = True
        _audit_fulltech(
            run,
            model_name,
            source_rows,
            full_rows,
            roi_rows,
            ca_rows,
            fulltech_rows,
            pair_ids,
            pair_run_rows,
            coefficients,
            model_input_hw,
            temp_dir,
        )
        candidate_accounting = _candidate_accounting(ca_rows, pair_ids)
        _write_csv(
            temp_dir / "cost_candidate_accounting.csv",
            [{"model": model_name, **candidate_accounting}],
            ["model", *candidate_accounting.keys()],
        )
        if differences:
            model, dataset, config = stage02._load_model(model_name)
            targets_by_id, difficult_by_id, image_paths, _dataset_root = _collect_targets(
                dataset, config, source_rows, roi_rows, full_rows,
                {row["frame_id"] for row in differences},
            )
            for row in differences:
                image_path = image_paths[row["frame_id"]]
                if not image_path.is_file():
                    raise FileNotFoundError(f"Missing divergence image: {image_path}")
            (temp_dir / "visualizations").mkdir()
            _summarize_methods(
                model_name,
                differences,
                source_rows,
                full_rows,
                method_logs,
                targets_by_id,
                difficult_by_id,
                coefficients,
                pilot_keys,
                image_paths,
                temp_dir,
            )
            nms_iou = float(
                config.get("benchmark_params", {}).get("inference", {}).get(
                    "nms_iou", stage02.NMS_IOU
                )
            )
            if abs(nms_iou - stage02.NMS_IOU) > 1e-12:
                raise ValueError(f"Frozen detector NMS threshold changed: {nms_iou}")
            _run_repeated_timing(
                model_name,
                profile,
                model,
                dataset,
                config,
                source_rows,
                full_rows,
                roi_rows,
                differences,
                coefficients,
                nms_iou,
                pilot_keys,
                temp_dir,
                repeats,
            )
        else:
            _write_csv(
                temp_dir / "method_comparison.csv",
                [{
                    "model": model_name,
                    "evaluation_slice": "all_divergent",
                    "method": method,
                    "frames": 0,
                    "held_out_frames": 0,
                    "result": "empty divergence subset; metrics not estimable",
                } for method in COMPARE_METHODS],
                ["model", "evaluation_slice", "method", "frames", "held_out_frames", "result"],
            )
            (temp_dir / "visualizations").mkdir()
        _write_csv(
            temp_dir / "frame_comparison.csv",
            _frame_comparison_rows(differences),
            [
                "frame_order_index", "frame_id", "video_id", "frame_index",
                "data_split",
                "candidate_roi_count", "cost_candidate_evaluations",
                "positive_cost_candidate_evaluations", "pair_eval_frame",
                "forced_fallback", "difference_type", "ca_segment_count",
                "overlap_segment_count", "ca_segments_xyxy",
                "overlap_segments_xyxy", "ca_equals_overlap_hull",
                "overlap_method_components_pairwise_disjoint",
                "method_geometry_differs",
                "used_crop_geometry_differs", "ca_method_segments_xyxy",
                "overlap_method_segments_xyxy", "ca_method_equals_overlap_hull",
                "roi_input_hash",
                "ca_tp_iou50_diagnostic", "ca_fp_iou50_diagnostic",
                "ca_fn_iou50_diagnostic", "overlap_tp_iou50_diagnostic",
                "overlap_fp_iou50_diagnostic", "overlap_fn_iou50_diagnostic",
                "ca_minus_overlap_diagnostic_score",
            ],
        )
        (temp_dir / "visualizations").mkdir(exist_ok=True)
        _write_manifest_immutable(
            MANIFEST_ROOT / f"ca_divergence_{model_name}.json", manifest
        )
        os.replace(str(temp_dir), str(final_dir))
    except Exception:
        print(f"Incomplete diagnostic output preserved at: {temp_dir}", flush=True)
        raise
    return {
        "model": model_name,
        "source_frames": len(source_rows),
        "pair_eval_frames": len(pair_ids),
        "divergent_frames": len(differences),
        "divergent_share_all": manifest["divergent_share_of_source"],
        "divergent_share_pair_eval": manifest["divergent_share_of_pair_eval"],
        "held_out_divergent_frames": heldout_divergence_count,
        "candidate_accounting": candidate_accounting,
        "output": str(final_dir.relative_to(ROOT)),
        "manifest": str((MANIFEST_ROOT / f"ca_divergence_{model_name}.json").relative_to(ROOT)),
    }


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=tuple(MODEL_RUNS),
        default=list(MODEL_RUNS),
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help="Alternating-order CA/OVERLAP timing passes on divergent frames.",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    return args


def main():
    args = _parse_args()
    results = [_process_model(model_name, args.repeats) for model_name in args.models]
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
