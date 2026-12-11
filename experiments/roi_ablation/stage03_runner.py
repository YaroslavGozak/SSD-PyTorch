"""Stateful end-to-end ROI formation and organization ablation."""

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from experiments.roi_ablation import pair_eval_subset, stage02_runner as stage02
from tools.trackers.sort_tracker import SortTracker


ROOT = stage02.ROOT
MODEL_NAMES = stage02.SUPPORTED_MODELS
DEFAULT_MODEL = "yolo26n"
DEFAULT_STAGE02_ROOTS = {
    "yolo26n": ROOT / "outputs" / "roi_ablation" / "02_yolo26n",
    "roi_ssd_mobilenet": ROOT / "outputs" / "roi_ablation" / "02_ca_speedup",
}
FORMATIONS = ("STATIC", "SORT")
SLICES = (
    "all",
    "calibration",
    "final_candidate",
    "non_forced_roi",
    "target_all",
    "target_final_candidate",
)
SORT_PARAMETERS = {
    "max_age": 10,
    "min_hits": 3,
    "iou_threshold": 0.3,
    "hold_last_for_frames": 3,
    "min_roi_size": 2,
}
UNEXECUTED = [
    {
        "configuration": "paper-faithful PaD",
        "reason": (
            "The paper does not fully specify deterministic layout/tie-breaking, "
            "and the current native-scale packer is documented as a controlled adaptation."
        ),
    },
    {
        "configuration": "full AutoFocus",
        "reason": (
            "The repository has no learned FocusPixel head or multi-scale focus-stacking "
            "pipeline; FCG remains a geometric adaptation."
        ),
    },
    {
        "configuration": "additional backbone",
        "reason": (
            "No additional backbone has a compatible frozen Stage 3 operational "
            "selection, cost profile, and Stage 02 cache."
        ),
    },
    {
        "configuration": "GT trajectory identity metrics",
        "reason": (
            "The audited labels contain class and box coordinates but no GT instance "
            "or track IDs."
        ),
    },
]

SUMMARY_FIELDS = (
    "formation",
    "method",
    "slice",
    "num_frames",
    "mAP50",
    "mAP50_95",
    "recall50",
    "FPS_total",
    "total_time_s",
    "latency_mean_ms",
    "latency_median_ms",
    "latency_p95_ms",
    "detector_calls",
    "mean_candidate_rois",
    "mean_method_segments",
    "mean_tracker_rois",
    "mean_tracker_tracks",
    "full_frame_fraction",
    "tensor_pixels_over_full_frame_input",
    "gt_full_coverage",
    "gt_90_percent_coverage",
    "roi_formation_s",
    "packing_s",
    "preprocessing_s",
    "inference_s",
    "postprocess_s",
    "tracker_update_s",
    "fallback_reasons",
)


def _frame_id(row):
    return f"{row['video_id']}:{int(row['frame_index'])}"


def _validate_sequence_order(rows):
    closed_videos = set()
    current_video = None
    previous_frame = None
    for row in rows:
        video_id = str(row["video_id"])
        frame_index = int(row["frame_index"])
        if video_id != current_video:
            if video_id in closed_videos:
                raise ValueError(
                    f"Source manifest interleaves video sequence {video_id}"
                )
            if current_video is not None:
                closed_videos.add(current_video)
            current_video = video_id
            previous_frame = None
        if previous_frame is not None and frame_index != previous_frame + 1:
            raise ValueError(
                f"Source frames are not contiguous and ordered in video {video_id}"
            )
        previous_frame = frame_index


def _run_matrix(model_name):
    methods = stage02._methods_for_model(model_name)
    organizations = [method for method in methods if method != "FULL"]
    return [("COMMON", "FULL")] + [
        (formation, method)
        for formation in FORMATIONS
        for method in organizations
    ]


def _build_tracker(formation, selection, model_input_hw):
    if formation == "STATIC":
        return stage02._build_tracker(selection, model_input_hw)
    if formation == "SORT":
        tracker = SortTracker(
            **SORT_PARAMETERS,
            conf_det_min=float(selection["operational_conf"]),
            pad_x=int(selection["padding"]),
            pad_y=int(selection["padding"]),
            model_input_size=tuple(model_input_hw),
        )
        tracker.reset()
        return tracker
    raise ValueError(f"Unknown ROI formation: {formation}")


def _tracker_parameters(formation, selection, model_input_hw):
    if formation == "STATIC":
        return {
            "tracker_type": "StaticPaddingTracker",
            **stage02._tracker_parameters(selection, model_input_hw),
        }
    if formation == "SORT":
        return {
            "tracker_type": "SortTracker",
            **SORT_PARAMETERS,
            "conf_det_min": float(selection["operational_conf"]),
            "pad_x": int(selection["padding"]),
            "pad_y": int(selection["padding"]),
            "model_input_size": list(model_input_hw),
        }
    if formation == "COMMON":
        return {
            "tracker_type": "StaticPaddingTracker",
            "note": "The shared FULL baseline updates its tracker but never consumes ROIs.",
            **stage02._tracker_parameters(selection, model_input_hw),
        }
    raise ValueError(f"Unknown ROI formation: {formation}")


def _make_configuration_rows(model_name):
    rows = []
    for formation, method in _run_matrix(model_name):
        tracker_formation = "STATIC" if formation == "COMMON" else formation
        rows.append({
            "configuration": f"{formation.lower()}__{method.lower().replace('-', '_')}",
            "formation": formation,
            "tracker_formation": tracker_formation,
            "method": method,
        })
    return rows


def _load_target_ids(
    subset_manifest,
    source_rows,
    cache_metadata,
    stage02_root,
    model_name,
):
    ca_frames = Path(stage02_root) / "evaluation" / "ca_frames.jsonl"
    if not ca_frames.is_file():
        raise FileNotFoundError(f"Missing Stage 02 CA source log: {ca_frames}")
    document = pair_eval_subset.load_subset_document(
        subset_manifest,
        source_rows,
        cache_metadata["source_manifest_sha256"],
        tracker_roi_cache_sha256=cache_metadata["tracker_roi_cache_sha256"],
        ca_frames_sha256=stage02._sha256(ca_frames),
        expected_model=model_name,
    )
    return document, {frame["frame_id"] for frame in document["frames"]}


def _full_fallback_reason(candidate_rois, frame_index):
    if not candidate_rois:
        return "no_segments"
    if int(frame_index) % stage02.KEY_FRAME_INTERVAL == 0:
        return "periodic_keyframe"
    return ""


def _slice_indices(name, rows, pilot_keys, target_ids):
    if name == "all":
        return list(range(len(rows)))
    if name == "calibration":
        return [
            index for index, row in enumerate(rows)
            if (str(row["video_id"]), int(row["frame_index"])) in pilot_keys
        ]
    if name == "final_candidate":
        return [
            index for index, row in enumerate(rows)
            if (str(row["video_id"]), int(row["frame_index"])) not in pilot_keys
        ]
    if name == "non_forced_roi":
        return [
            index for index, row in enumerate(rows)
            if not row["common_forced_full_frame"]
        ]
    if name == "target_all":
        return [index for index, row in enumerate(rows) if row["frame_id"] in target_ids]
    if name == "target_final_candidate":
        return [
            index for index, row in enumerate(rows)
            if row["frame_id"] in target_ids
            and (str(row["video_id"]), int(row["frame_index"])) not in pilot_keys
        ]
    raise ValueError(f"Unknown Stage 03 results slice: {name}")


def _summarize_configuration(
    formation,
    method,
    rows,
    predictions,
    targets,
    difficult,
    full_rows,
    pilot_keys,
    target_ids,
):
    summaries = []
    for slice_name in SLICES:
        indices = _slice_indices(slice_name, rows, pilot_keys, target_ids)
        selected = [rows[index] for index in indices]
        total_time = sum(float(row["total_latency_s"]) for row in selected)
        total_gt = sum(int(row["gt_count"]) for row in selected)
        full_coverage = sum(
            int(row["gt_fully_covered_by_one_segment"]) for row in selected
        )
        coverage_90 = sum(
            int(row["gt_covered_at_least_90_percent_by_one_segment"])
            for row in selected
        )
        tensor_pixels = sum(int(row["tensor_pixels"]) for row in selected)
        full_pixels = sum(
            int(full_rows[index]["model_input_hw"][0])
            * int(full_rows[index]["model_input_hw"][1])
            for index in indices
        )
        if indices:
            metrics = stage02._evaluate_predictions(
                [predictions[index] for index in indices],
                [targets[index] for index in indices],
                [difficult[index] for index in indices],
            )
        else:
            metrics = {"mAP50": None, "mAP50_95": None, "recall50": None}

        fallback_reasons = dict(Counter(
            row["fallback_reason"] for row in selected if row["fallback_reason"]
        ))
        summaries.append({
            "formation": formation,
            "method": method,
            "slice": slice_name,
            "num_frames": len(indices),
            **metrics,
            "FPS_total": len(indices) / total_time if total_time > 0 else None,
            "total_time_s": total_time,
            "latency_mean_ms": (
                total_time / len(indices) * 1000 if indices else None
            ),
            "latency_median_ms": (
                float(np.median(
                    [float(row["total_latency_s"]) for row in selected]
                ) * 1000) if selected else None
            ),
            "latency_p95_ms": (
                float(np.percentile(
                    [float(row["total_latency_s"]) for row in selected], 95
                ) * 1000) if selected else None
            ),
            "detector_calls": sum(int(row["detector_calls"]) for row in selected),
            "mean_candidate_rois": (
                sum(int(row["candidate_roi_count"]) for row in selected) / len(indices)
                if indices else None
            ),
            "mean_method_segments": (
                sum(int(row["method_segment_count"]) for row in selected) / len(indices)
                if indices else None
            ),
            "mean_tracker_rois": (
                sum(int(row["next_tracker_roi_count"]) for row in selected) / len(indices)
                if indices else None
            ),
            "mean_tracker_tracks": (
                sum(int(row["next_tracker_track_count"]) for row in selected) / len(indices)
                if indices else None
            ),
            "full_frame_fraction": (
                sum(bool(row["used_full_frame"]) for row in selected) / len(indices)
                if indices else None
            ),
            "tensor_pixels_over_full_frame_input": (
                tensor_pixels / full_pixels if full_pixels else None
            ),
            "gt_full_coverage": full_coverage / total_gt if total_gt else None,
            "gt_90_percent_coverage": coverage_90 / total_gt if total_gt else None,
            "roi_formation_s": sum(float(row["roi_formation_s"]) for row in selected),
            "packing_s": sum(float(row["packing_s"]) for row in selected),
            "preprocessing_s": sum(float(row["preprocessing_s"]) for row in selected),
            "inference_s": sum(float(row["inference_s"]) for row in selected),
            "postprocess_s": sum(float(row["postprocess_s"]) for row in selected),
            "tracker_update_s": sum(float(row["tracker_update_s"]) for row in selected),
            "fallback_reasons": json.dumps(fallback_reasons, sort_keys=True),
        })
    return summaries


def _write_csv_exclusive(path, fields, rows):
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _run_configuration(
    configuration,
    model,
    dataset,
    config,
    profile,
    selection,
    selected_rows,
    selected_orders,
    full_rows,
    dataset_indices,
    output_dir,
    model_name,
    target_ids,
    pilot_keys,
):
    formation = configuration["formation"]
    tracker_formation = configuration["tracker_formation"]
    method = configuration["method"]
    model_input_hw = stage02._model_input_size(
        config["dataset_params"]["im_size"]
    )
    tracker = None
    tracker_video = None
    next_rois = []
    records = []
    predictions, targets, difficult = [], [], []
    log_path = output_dir / "frames" / f"{configuration['configuration']}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(
        Subset(dataset, dataset_indices),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )
    coefficients = {
        "K_ms": float(profile["K_ms"]),
        "c_ms_per_pixel": float(profile["c_ms_per_pixel"]),
    }
    nms_iou = float(
        config.get("benchmark_params", {}).get("inference", {}).get(
            "nms_iou", stage02.NMS_IOU
        )
    )

    with log_path.open("x", encoding="utf-8") as stream, torch.inference_mode():
        for order, (batch, source_row, full_row) in enumerate(
            zip(loader, selected_rows, full_rows)
        ):
            expected_order = selected_orders[order]
            frame_id = _frame_id(source_row)
            if (
                full_row.get("frame_id") != frame_id
                or int(full_row.get("frame_order_index", -1)) != expected_order
            ):
                raise ValueError(f"Full-frame cache does not align at {frame_id}")

            image_tensor, target_batch, _filename = batch
            frame_hw = tuple(map(int, full_row["frame_hw"]))
            frame_index = int(source_row["frame_index"])
            video_id = str(source_row["video_id"])
            if tracker is None or video_id != tracker_video:
                tracker = _build_tracker(
                    tracker_formation, selection, model_input_hw
                )
                next_rois = []
                tracker_video = video_id

            candidate_rois = [list(map(int, roi)) for roi in next_rois]
            common_reason = _full_fallback_reason(candidate_rois, frame_index)
            roi_input_hash = stage02._roi_input_hash(frame_id, candidate_rois)
            roi_row = {
                "candidate_rois_xyxy": candidate_rois,
                "forced_full_frame": bool(common_reason),
                "forced_fallback_reason": common_reason,
            }
            gt, diff = stage02.extract_gt_for_map(
                target_batch,
                dataset.idx2label,
                frame_hw[1],
                frame_hw[0],
            )
            method_started = time.perf_counter()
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
            method_wall_s = time.perf_counter() - method_started
            coverage = stage02._gt_coverage(
                gt, result["segments_used_xyxy"], frame_hw
            )

            operational_detections = [
                detection
                for detection in result["detections"]
                if float(detection["confidence"]) >= float(selection["operational_conf"])
            ]
            tracker_started = time.perf_counter()
            tracker_result = tracker.update(operational_detections, frame_hw)
            tracker_update_s = time.perf_counter() - tracker_started
            next_rois = stage02._tracker_rois(tracker_result, frame_hw)

            reused_full = method == "FULL" or bool(result["fallback_reason"])
            detector_calls = 1 if reused_full else int(result["detector_calls"])
            used_full_frame = bool(reused_full)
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
            total_latency_s = max(component_s, method_wall_s) + tracker_update_s
            tensor_h, tensor_w = map(int, image_tensor.shape[-2:])
            record = {
                "frame_order_index": expected_order,
                "frame_id": frame_id,
                "video_id": video_id,
                "frame_index": frame_index,
                "formation": formation,
                "tracker_formation": tracker_formation,
                "method": method,
                "target_pair_eval": frame_id in target_ids,
                "roi_input_hash": roi_input_hash,
                "candidate_roi_count": len(candidate_rois),
                "candidate_rois_xyxy": candidate_rois,
                "common_forced_full_frame": bool(common_reason),
                "common_fallback_reason": common_reason,
                "used_full_frame": used_full_frame,
                "fallback_reason": result["fallback_reason"],
                "method_segment_count": int(result["method_segment_count"]),
                "segments_used_xyxy": result["segments_used_xyxy"],
                "detections": result["detections"],
                "operational_detections": operational_detections,
                "next_tracker_roi_count": len(next_rois),
                "next_tracker_track_count": len(tracker_result["tracks"]),
                "next_tracker_tracks": tracker_result["tracks"],
                "detector_calls": detector_calls,
                "network_forwards": detector_calls,
                "tensor_shapes_hw": result["tensor_shapes_hw"],
                "tensor_pixels": int(result["tensor_pixels"]),
                "tensor_pixels_over_full_frame_input": (
                    int(result["tensor_pixels"]) / (tensor_h * tensor_w)
                ),
                "gt_count": int(coverage["gt_count"]),
                "gt_fully_covered_by_one_segment": int(coverage["fully_covered"]),
                "gt_covered_at_least_90_percent_by_one_segment": int(
                    coverage["covered_90_percent"]
                ),
                "roi_formation_s": float(result["roi_formation_s"]),
                "packing_s": float(result["packing_s"]),
                "preprocessing_s": float(result["preprocessing_s"]),
                "inference_s": float(result["inference_s"]),
                "postprocess_s": float(result["postprocess_s"]),
                "tracker_update_s": tracker_update_s,
                "total_latency_s": total_latency_s,
                "cost_candidate_evaluations": len(result["cost_decisions"]),
                "positive_cost_candidate_evaluations": sum(
                    bool(decision["merged"])
                    for decision in result["cost_decisions"]
                ),
                "packed_rejected_count": int(result["packed_rejected_count"]),
            }
            stream.write(json.dumps(stage02.clean(record), allow_nan=False) + "\n")
            records.append(record)
            predictions.append(stage02._map_predictions(result["detections"]))
            targets.append(gt)
            difficult.append(diff)
            if (order + 1) % 25 == 0 or order + 1 == len(selected_rows):
                stream.flush()
                print(
                    f"[{model_name}/{configuration['configuration']}] "
                    f"{order + 1}/{len(selected_rows)} frames",
                    flush=True,
                )

    if len(records) != len(selected_rows):
        raise RuntimeError(
            f"{configuration['configuration']} processed {len(records)} of "
            f"{len(selected_rows)} selected frames"
        )
    summaries = _summarize_configuration(
        formation,
        method,
        records,
        predictions,
        targets,
        difficult,
        full_rows,
        pilot_keys,
        target_ids,
    )
    return summaries


def _load_subset_manifest_path(model_name):
    if model_name == "yolo26n":
        return (
            ROOT
            / "experiments"
            / "roi_ablation"
            / "subsets"
            / "yolo26n_ca_pair_eval.json"
        )
    return (
        ROOT
        / "experiments"
        / "roi_ablation"
        / "subsets"
        / "ca_pair_eval_800.json"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, default=DEFAULT_MODEL)
    parser.add_argument("--scope", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--smoke-videos", type=int, default=1)
    parser.add_argument("--stage02-root", type=Path)
    parser.add_argument("--subset-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)

    stage02_root = (args.stage02_root or DEFAULT_STAGE02_ROOTS[args.model]).resolve()
    subset_manifest = (args.subset_manifest or _load_subset_manifest_path(args.model)).resolve()
    if not subset_manifest.is_file():
        raise FileNotFoundError(f"Missing model-specific Stage 02 target manifest: {subset_manifest}")
    if args.scope == "smoke" and args.smoke_videos < 1:
        parser.error("--smoke-videos must be at least one")

    default_scope = (
        f"smoke_{args.smoke_videos}_videos" if args.scope == "smoke" else "full"
    )
    output_dir = (
        args.output_dir
        or ROOT / "outputs" / "roi_ablation" / "03_end_to_end"
        / args.model / default_scope
    ).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite Stage 03 output directory: {output_dir}"
        )

    source_rows, pilot_rows, final_rows, provenance, profile = stage02._load_inputs(
        stage02_root,
        require_profile=True,
        model_name=args.model,
    )
    _validate_sequence_order(source_rows)
    full_cache, unused_shared_roi_cache, cache_metadata = stage02._load_caches(
        stage02_root,
        "full",
        args.model,
    )
    del unused_shared_roi_cache
    if len(full_cache) != len(source_rows):
        raise ValueError(
            f"Expected a full {len(source_rows)}-frame cache, found {len(full_cache)}"
        )
    subset_document, target_ids = _load_target_ids(
        subset_manifest,
        source_rows,
        cache_metadata,
        stage02_root,
        args.model,
    )
    source_by_id = {_frame_id(row): row for row in source_rows}
    source_order_by_id = {
        _frame_id(row): order for order, row in enumerate(source_rows)
    }
    full_by_id = {row["frame_id"]: row for row in full_cache}
    if len(source_by_id) != len(source_rows) or len(full_by_id) != len(full_cache):
        raise ValueError("Source manifest or full-frame cache contains duplicate frame IDs")
    missing_cache_ids = set(source_by_id) - set(full_by_id)
    if missing_cache_ids:
        raise ValueError(
            f"Full-frame cache is missing source IDs: {sorted(missing_cache_ids)[:5]}"
        )

    selected_rows = (
        list(source_rows)
        if args.scope == "full"
        else stage02._select_scope_rows(source_rows, "smoke", args.smoke_videos)
    )
    selected_orders = [source_order_by_id[_frame_id(row)] for row in selected_rows]
    selected_full_rows = [full_by_id[_frame_id(row)] for row in selected_rows]
    for order, full_row in zip(selected_orders, selected_full_rows):
        if int(full_row.get("frame_order_index", -1)) != order:
            raise ValueError("Full-frame cache does not preserve source-manifest order")

    model, dataset, config = stage02._load_model(args.model)
    stage02._warm_model(model, profile)
    dataset_indices = stage02._manifest_dataset_indices(
        dataset, config, selected_rows
    )
    selection = stage02.stage4._read_stage3_selection(args.model)
    nms_iou = float(
        config.get("benchmark_params", {}).get("inference", {}).get(
            "nms_iou", stage02.NMS_IOU
        )
    )
    pilot_keys = {
        (str(row["video_id"]), int(row["frame_index"])) for row in pilot_rows
    }
    configuration_rows = _make_configuration_rows(args.model)
    input_size = stage02._model_input_size(config["dataset_params"]["im_size"])
    run_config = {
        "stage": "03_end_to_end",
        "model": args.model,
        "scope": args.scope,
        "smoke_videos": args.smoke_videos if args.scope == "smoke" else None,
        "source_frames_processed": len(selected_rows),
        "source_manifest_sha256": provenance["source_manifest_sha256"],
        "stage02_root": str(stage02_root),
        "stage02_cache_metadata_sha256": stage02._sha256(
            stage02_root / "cache" / "full" / "cache_metadata.json"
        ),
        "full_detection_cache_sha256": cache_metadata["full_detection_cache_sha256"],
        "shared_stage02_roi_cache_used": False,
        "stage02_ca_target_manifest": str(subset_manifest),
        "target_subset_id": subset_document["subset_id"],
        "target_frame_count": subset_document["frame_count"],
        "target_video_count": subset_document["video_count"],
        "target_ids_sha256": subset_document["frame_ids_sha256"],
        "target_frames_in_scope": sum(
            _frame_id(row) in target_ids for row in selected_rows
        ),
        "pilot_frames": len(pilot_rows),
        "final_candidate_frames": len(final_rows),
        "stage3_selection": selection,
        "model_input_hw": list(input_size),
        "model_roi_grid": stage02._model_roi_grid(args.model),
        "keyframe_interval": stage02.KEY_FRAME_INTERVAL,
        "full_fallback_policy": (
            "No previous-frame tracker ROIs, then periodic source frame index "
            "divisible by keyframe_interval; FULL-TECH may additionally select "
            "full-frame inference by the frozen cost model."
        ),
        "cost_profile_sha256": cache_metadata.get("cost_profile_sha256"),
        "cost_coefficients": {
            "K_ms": float(profile["K_ms"]),
            "c_ms_per_pixel": float(profile["c_ms_per_pixel"]),
        },
        "nms_iou_threshold": nms_iou,
        "evaluation_confidence": stage02.stage4.QUALITY_CONFIDENCE,
        "trajectory_metrics": {
            "status": "unavailable",
            "reason": (
                "Audited validation labels contain class and box coordinates only; "
                "they do not provide ground-truth instance/track IDs."
            ),
        },
        "configurations": configuration_rows,
        "unexecuted": UNEXECUTED,
        "stage02_provenance": provenance,
    }
    stage02._write_json_exclusive(output_dir / "run_config.json", run_config)
    (output_dir / "frames").mkdir()

    summaries = []
    for configuration in configuration_rows:
        print(
            f"Starting {args.model}/{configuration['configuration']} "
            f"({len(selected_rows)} frames)",
            flush=True,
        )
        summaries.extend(_run_configuration(
            configuration,
            model,
            dataset,
            config,
            profile,
            selection,
            selected_rows,
            selected_orders,
            selected_full_rows,
            dataset_indices,
            output_dir,
            args.model,
            target_ids,
            pilot_keys,
        ))

    _write_csv_exclusive(output_dir / "summary.csv", SUMMARY_FIELDS, summaries)
    summary_document = {
        "model": args.model,
        "scope": args.scope,
        "source_frames_processed": len(selected_rows),
        "configuration_count": len(configuration_rows),
        "summary_csv": "summary.csv",
        "target_manifest": str(subset_manifest),
        "target_frame_count": subset_document["frame_count"],
        "target_frames_in_scope": sum(
            _frame_id(row) in target_ids for row in selected_rows
        ),
        "trajectory_metrics": run_config["trajectory_metrics"],
        "unexecuted": UNEXECUTED,
        "results": summaries,
    }
    stage02._write_json_exclusive(output_dir / "summary.json", summary_document)
    print(f"Completed Stage 03 {args.scope} run: {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
