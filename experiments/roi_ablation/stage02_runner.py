"""Open-loop controlled ROI-organization ablation on the frozen Stage 4 data."""

import argparse
import csv
import hashlib
import json
import math
import platform
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from experiments.cpu_pilot import run_pilot
from experiments import final_end_to_end_benchmark as stage4
from experiments.roi_ablation.roi_methods import (
    build_priority_map,
    generate_focus_chips,
    overlap_only_chips,
    pack_rois,
    remap_packed_detections,
)
from experiments.roi_ablation.pair_eval_subset import (
    filter_rows_to_subset,
    load_subset_document,
)
from tools.benchmarks.video_artifacts import clean
from tools.helpers.pipeline import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    _convert_rois_between_spaces,
    convert_crop_to_input_tensor,
    extract_gt_for_map,
    merge_detections_nms,
    run_model_inference,
    tensor_to_detection_list,
)
from tools.infer import compute_map
from tools.trackers.static_padding_tracker import StaticPaddingTracker


ROOT = Path(__file__).resolve().parents[2]
SOURCE_MANIFEST = ROOT / "final_experiments" / "01_audit" / "val_manifest.jsonl"
PILOT_MANIFEST = ROOT / "final_experiments" / "pilot_20261117" / "pilot_manifest.txt"
FINAL_MANIFEST = (
    ROOT / "final_experiments" / "pilot_20261117" / "final_eval_manifest_candidate.txt"
)
HISTORICAL_COST_PROFILE = (
    ROOT
    / "final_experiments"
    / "final_benchmark_20261111"
    / "core_i9_9900kf"
    / "cost_profiles_final.json"
)

DEFAULT_MODEL_NAME = "roi_ssd_mobilenet"
SUPPORTED_MODELS = tuple(stage4.MODEL_CONFIGS)
DEVICE_LABEL = "core_i9_9900kf"
NMS_IOU = 0.45
KEY_FRAME_INTERVAL = 10
FOCUSCHIP_PARAMS = {
    "cell_size": 16,
    "threshold": 0.5,
    "dilation_size": 3,
    "min_chip_cells": 16,
}
PAD_CANVASES = (150, 192, 256)
# Preserve PaD's nominal 150-pixel scale while satisfying YOLO's stride-32 input.
YOLO_PAD_CANVASES = (160, 192, 256)
METHODS = (
    "FULL",
    "NONE",
    "OVERLAP",
    "FCG",
    "CA",
    "FULL-TECH",
    "PAD-150",
    "PAD-192",
    "PAD-256",
)


def _methods_for_model(model_name):
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported Stage 02 model: {model_name}")
    canvases = YOLO_PAD_CANVASES if model_name == "yolo26n" else PAD_CANVASES
    return METHODS[:6] + tuple(f"PAD-{size}" for size in canvases)


def _model_roi_grid(model_name):
    try:
        return int(run_pilot.ROI_GRID[model_name])
    except KeyError as exc:
        raise ValueError(f"No ROI grid is defined for model {model_name}") from exc


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_hash(value):
    encoded = json.dumps(clean(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _read_jsonl(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_json_exclusive(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(clean(value), stream, indent=2, allow_nan=False)
        stream.write("\n")


def _validate_partition(source_rows, pilot_rows, final_rows):
    source_by_key = {}
    source_positions = {}
    for index, row in enumerate(source_rows):
        key = (str(row["video_id"]), int(row["frame_index"]))
        if key in source_by_key:
            raise ValueError(f"Duplicate source manifest frame: {key}")
        source_by_key[key] = row
        source_positions[key] = index

    subsets = []
    for name, rows in (("pilot", pilot_rows), ("final", final_rows)):
        keys = []
        seen = set()
        for row in rows:
            key = (str(row["video_id"]), int(row["frame_index"]))
            if key in seen:
                raise ValueError(f"Duplicate {name} frame: {key}")
            seen.add(key)
            source = source_by_key.get(key)
            if source is None:
                raise ValueError(f"{name} frame is absent from the source manifest: {key}")
            if row["image"] != source["image"] or row["label"] != source["label"]:
                raise ValueError(f"{name} image/label differs from source manifest: {key}")
            gt = json.loads(row["gt_json"])
            if gt != source["gt"]:
                raise ValueError(f"{name} GT differs from source manifest: {key}")
            keys.append(key)
        if [source_positions[key] for key in keys] != sorted(
            source_positions[key] for key in keys
        ):
            raise ValueError(f"{name} rows do not preserve source-manifest ordering")
        subsets.append(seen)

    pilot_keys, final_keys = subsets
    if pilot_keys & final_keys:
        raise ValueError("Calibration and final-candidate splits overlap")
    if pilot_keys | final_keys != set(source_by_key):
        raise ValueError("Calibration and final-candidate splits do not partition the source")
    return {
        "source_frames": len(source_rows),
        "pilot_frames": len(pilot_keys),
        "final_candidate_frames": len(final_keys),
        "overlap_frames": 0,
        "partition_exact": True,
    }


def _cost_profile_path(output_root):
    return (
        Path(output_root).resolve()
        / "cost_calibration"
        / DEVICE_LABEL
        / "cost_profiles_final.json"
    )


def _model_input_size(image_size):
    if isinstance(image_size, int):
        size = (image_size, image_size)
    elif isinstance(image_size, (list, tuple)) and len(image_size) == 2:
        size = tuple(int(value) for value in image_size)
    else:
        raise ValueError(f"Invalid model input size: {image_size}")
    if any(value <= 0 for value in size):
        raise ValueError(f"Model input dimensions must be positive: {size}")
    return size


def _tracker_parameters(selection, model_input_hw):
    padding = int(selection["padding"])
    return {
        "pad_x": padding,
        "pad_y": padding,
        "conf_det_min": float(selection["operational_conf"]),
        "model_input_size": tuple(model_input_hw),
        "hold_last_for_frames": 0,
    }


def _build_tracker(selection, model_input_hw):
    return StaticPaddingTracker(**_tracker_parameters(selection, model_input_hw))


def _load_inputs(
    output_root,
    require_profile=True,
    model_name=DEFAULT_MODEL_NAME,
):
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported Stage 02 model: {model_name}")
    if not SOURCE_MANIFEST.is_file():
        raise FileNotFoundError(f"Missing source manifest: {SOURCE_MANIFEST}")
    pilot, final, provenance = stage4._validate_frozen_inputs()
    source_rows = _read_jsonl(SOURCE_MANIFEST)
    partition = _validate_partition(source_rows, pilot, final)
    if partition["source_frames"] != 5064:
        raise ValueError(f"Expected 5064 source frames, found {partition['source_frames']}")
    source_sha256 = _sha256(SOURCE_MANIFEST)

    run_pilot._configure_runtime()
    runtime = run_pilot._runtime_environment()
    stage4._validate_device_label(DEVICE_LABEL, runtime)
    signature = stage4._runtime_signature(runtime)
    profile_path = _cost_profile_path(output_root)
    selection = stage4._read_stage3_selection(model_name)
    model_config = yaml.safe_load(
        stage4.MODEL_CONFIGS[model_name]["config"].read_text(encoding="utf-8")
    )
    model_input_hw = _model_input_size(model_config["dataset_params"]["im_size"])
    expected_profile = {
        "checkpoint_sha256": stage4.MODEL_CONFIGS[model_name]["checkpoint_sha256"],
        "config_sha256": stage4._sha256(stage4.MODEL_CONFIGS[model_name]["config"]),
        "evaluation_conf": stage4.QUALITY_CONFIDENCE,
        "operational_conf": float(selection["operational_conf"]),
        "padding": int(selection["padding"]),
        "stage3_selection_sha256": stage4._sha256(stage4._selection_path(model_name)),
        "runtime_signature": signature,
        "timing_mode": "inference_only_at_evaluation_conf",
    }
    profile = None
    if profile_path.is_file():
        profiles = json.loads(profile_path.read_text(encoding="utf-8"))["profiles"]
        matches = [
            item for item in profiles
            if item.get("model") == model_name and item.get("device") == DEVICE_LABEL
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one frozen cost profile for {model_name}/{DEVICE_LABEL}")
        profile = matches[0]
        mismatches = {
            key: (profile.get(key), expected)
            for key, expected in expected_profile.items()
            if profile.get(key) != expected
        }
        if mismatches:
            raise ValueError(
                f"Existing cost profile does not match frozen runtime inputs: {mismatches}"
            )
        if not math.isfinite(float(profile["K_ms"])) or not math.isfinite(
            float(profile["c_ms_per_pixel"])
        ):
            raise ValueError("Cost profile coefficients must be finite")
    elif require_profile:
        raise FileNotFoundError(
            f"Run --phase calibrate first; missing provenance-matched profile: {profile_path}"
        )

    provenance.update(partition)
    provenance.update({
        "source_manifest": str(SOURCE_MANIFEST.relative_to(ROOT)),
        "source_manifest_sha256": source_sha256,
        "source_manifest_sha256_matches_documented": (
            source_sha256 == stage4.EXPECTED_SOURCE_SHA256
        ),
        "pilot_manifest": str(PILOT_MANIFEST.relative_to(ROOT)),
        "final_candidate_manifest": str(FINAL_MANIFEST.relative_to(ROOT)),
        "cost_profile": str(profile_path.relative_to(ROOT)),
        "cost_profile_sha256": _sha256(profile_path) if profile is not None else None,
        "historical_cost_profile": str(HISTORICAL_COST_PROFILE.relative_to(ROOT)),
        "historical_cost_profile_sha256": _sha256(HISTORICAL_COST_PROFILE),
        "historical_cost_profile_compatible": False,
        "cost_profile_calibration": (
            "fresh calibration on the disjoint frozen 320-frame pilot split"
            if profile is not None else
            "not yet calibrated; the historical profile has different config and selection hashes"
        ),
        "runtime_environment": runtime,
        "runtime_signature": signature,
        "model": model_name,
        "checkpoint_sha256": expected_profile["checkpoint_sha256"],
        "config_sha256": expected_profile["config_sha256"],
        "evaluation_confidence": expected_profile["evaluation_conf"],
        "operational_confidence_for_selection": expected_profile["operational_conf"],
        "full_frame_detection_confidence_threshold": expected_profile["evaluation_conf"],
        "tracker_type": "StaticPaddingTracker",
        "tracker_confidence_threshold": expected_profile["operational_conf"],
        "tracker_parameters": _tracker_parameters(selection, model_input_hw),
        "cost_coefficients": {
            "K_ms": float(profile["K_ms"]),
            "c_ms_per_pixel": float(profile["c_ms_per_pixel"]),
        } if profile is not None else None,
        "keyframe_interval": KEY_FRAME_INTERVAL,
        "focuschip_parameters": FOCUSCHIP_PARAMS,
        "pad_canvas_variants_model_input_pixels": list(
            YOLO_PAD_CANVASES if model_name == "yolo26n" else PAD_CANVASES
        ),
        "pad_resize": False,
        "model_roi_grid": _model_roi_grid(model_name),
        "implementation_sha256": {
            path.relative_to(ROOT).as_posix(): _sha256(path)
            for path in (
                Path(__file__).resolve(),
                ROOT / "experiments" / "roi_ablation" / "roi_methods.py",
                ROOT / "tools" / "helpers" / "pipeline.py",
                ROOT / "tools" / "trackers" / "static_padding_tracker.py",
                ROOT / "experiments" / "cpu_pilot" / "run_pilot.py",
            )
        },
        "software_versions": {
            "python": platform.python_version(),
            "pytorch": str(torch.__version__),
            "numpy": str(np.__version__),
            "opencv": str(cv2.__version__),
        },
        "nms_iou_threshold": NMS_IOU,
        "seed": None,
        "warmup_per_profile_shape": (
            int(profile.get("warmup_per_shape", 0)) if profile is not None else 0
        ),
        "cost_profile_shapes": profile.get("shapes", []) if profile is not None else [],
        "open_loop": True,
        "ground_truth_used_for_roi_generation": False,
        "full_cache_timing_included_in_method_latency": True,
        "offline_cache_preparation_in_method_latency": False,
        "source_manifest_mismatch_note": (
            "The current manifest SHA differs from the older documented SHA; "
            "Stage 4 row-level source/label/GT checks passed and this current exact "
            "manifest is used without substitution."
            if source_sha256 != stage4.EXPECTED_SOURCE_SHA256
            else ""
        ),
    })
    return source_rows, pilot, final, provenance, profile


def _select_scope_rows(source_rows, scope, smoke_videos):
    if scope == "full":
        return list(source_rows)
    video_order = list(dict.fromkeys(str(row["video_id"]) for row in source_rows))
    if not 1 <= smoke_videos <= len(video_order):
        raise ValueError(f"--smoke-videos must be between 1 and {len(video_order)}")
    selected_videos = set(video_order[:smoke_videos])
    return [row for row in source_rows if str(row["video_id"]) in selected_videos]


def _frame_id(row):
    return f"{row['video_id']}:{int(row['frame_index'])}"


def _fallback_reason(candidate_rois, frame_index):
    if not candidate_rois:
        return "no_segments"
    if int(frame_index) % KEY_FRAME_INTERVAL == 0:
        return "periodic_keyframe"
    return ""


def _roi_input_hash(frame_id, rois):
    return _json_hash({
        "frame_id": str(frame_id),
        "candidate_rois_xyxy": [list(map(int, roi)) for roi in rois],
    })


def _cache_path(output_root, scope, name):
    return Path(output_root) / "cache" / scope / name


def _load_model(model_name=DEFAULT_MODEL_NAME):
    model, dataset, config, evaluation_conf, padding = stage4._load_model_and_dataset(
        run_pilot, model_name
    )
    if int(evaluation_conf * 1000) != int(stage4.QUALITY_CONFIDENCE * 1000):
        raise ValueError("Loaded model confidence differs from the frozen evaluation threshold")
    selection = stage4._read_stage3_selection(model_name)
    if padding != int(selection["padding"]):
        raise ValueError(
            f"Loaded model padding differs from the frozen Stage 3 selection: {padding}"
        )
    if set(dataset.idx2label) != set(range(31)):
        raise ValueError("Selected detector class map is not the frozen 31-label mapping")
    model.eval()
    return model, dataset, config


def _warm_model(model, profile):
    shapes = [
        (int(shape["height"]), int(shape["width"]))
        for shape in profile.get("shapes", [])
    ]
    repetitions = int(profile.get("warmup_per_shape", 0))
    if not shapes or repetitions < 1:
        raise ValueError("Frozen cost profile has no usable detector warm-up protocol")
    with torch.inference_mode():
        for height, width in shapes:
            batch = torch.zeros((1, 3, height, width), dtype=torch.float32)
            for _ in range(repetitions):
                run_model_inference(model, batch)


def _manifest_dataset_indices(dataset, config, rows):
    dataset_root = run_pilot._dataset_root(config)
    indices = run_pilot._dataset_indices(dataset, rows, dataset_root)
    if len(indices) != len(rows):
        raise ValueError("Manifest-to-dataset mapping did not preserve all selected rows")
    return indices


def _batch_image_path(batch):
    filename = batch[2]
    return filename[0] if isinstance(filename, (list, tuple)) else filename


def _infer_full_frame(model, idx2label, image_tensor, frame_hw):
    model_h, model_w = map(int, image_tensor.shape[-2:])
    frame_h, frame_w = frame_hw
    start = time.perf_counter()
    _, output = run_model_inference(model, image_tensor.float())
    inference_s = time.perf_counter() - start
    start = time.perf_counter()
    detections = tensor_to_detection_list(
        output[0], idx2label, frame_w, frame_h
    )
    detections = merge_detections_nms(detections, NMS_IOU)
    detections = [
        detection for detection in detections
        if float(detection["confidence"]) >= stage4.QUALITY_CONFIDENCE
    ]
    postprocess_s = time.perf_counter() - start
    return {
        "detections": detections,
        "inference_s": inference_s,
        "postprocess_s": postprocess_s,
        "model_input_hw": [model_h, model_w],
    }


def _tracker_rois(tracked, frame_hw):
    frame_h, frame_w = frame_hw
    candidate_rois = []
    for record in tracked["rois"]:
        values = record.get("roi")
        if values is None:
            continue
        x1, y1, x2, y2 = [int(round(float(value))) for value in values]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame_w, x2), min(frame_h, y2)
        if x2 > x1 and y2 > y1:
            candidate_rois.append([x1, y1, x2, y2])
    return sorted(candidate_rois, key=lambda box: (box[1], box[0], box[3], box[2]))


def _build_caches(
    output_root,
    scope,
    source_rows,
    provenance,
    profile,
    smoke_videos,
    model_name=DEFAULT_MODEL_NAME,
):
    cache_dir = Path(output_root) / "cache" / scope
    if cache_dir.exists() and any(cache_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite immutable {scope} cache: {cache_dir}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    selected_rows = _select_scope_rows(source_rows, scope, smoke_videos)
    model, dataset, config = _load_model(model_name)
    _warm_model(model, profile)
    indices = _manifest_dataset_indices(dataset, config, selected_rows)
    loader = DataLoader(Subset(dataset, indices), batch_size=1, shuffle=False, num_workers=0)

    full_path = _cache_path(output_root, scope, "full_detections.jsonl")
    roi_path = _cache_path(output_root, scope, "tracker_rois.jsonl")
    selection = stage4._read_stage3_selection(model_name)
    model_input_hw = _model_input_size(config["dataset_params"]["im_size"])
    tracker = None
    current_video = None
    next_rois = []
    previous_source_order = -1
    selected_source_order = {
        _frame_id(row): index for index, row in enumerate(source_rows)
    }

    with full_path.open("x", encoding="utf-8") as full_stream, roi_path.open(
        "x", encoding="utf-8"
    ) as roi_stream, torch.inference_mode():
        for batch, row in zip(loader, selected_rows):
            image_tensor, _target_batch, _fname = batch
            if tuple(map(int, image_tensor.shape[-2:])) != model_input_hw:
                raise ValueError(
                    "Dataset tensor dimensions differ from the locked model input size: "
                    f"{tuple(image_tensor.shape[-2:])} != {model_input_hw}"
                )
            image_path = _batch_image_path(batch)
            if Path(image_path).resolve() != (
                run_pilot._dataset_root(config) / row["image"]
            ).resolve():
                raise ValueError(f"Dataset returned an unexpected image for {_frame_id(row)}")
            frame_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if frame_bgr is None:
                raise OSError(f"Cannot read source image: {image_path}")
            frame_h, frame_w = map(int, frame_bgr.shape[:2])
            video_id = str(row["video_id"])
            frame_index = int(row["frame_index"])
            if current_video != video_id:
                if tracker is not None:
                    tracker.reset()
                tracker = _build_tracker(selection, model_input_hw)
                next_rois = []
                current_video = video_id
            source_order = selected_source_order[_frame_id(row)]
            if source_order <= previous_source_order:
                raise ValueError("Selected source rows are not in strictly increasing order")
            previous_source_order = source_order

            candidate_rois = [list(roi) for roi in next_rois]
            forced = _fallback_reason(candidate_rois, frame_index)
            roi_record = {
                "frame_order_index": source_order,
                "frame_id": _frame_id(row),
                "video_id": video_id,
                "frame_index": frame_index,
                "candidate_rois_xyxy": candidate_rois,
                "candidate_roi_count": len(candidate_rois),
                "forced_full_frame": bool(forced),
                "forced_fallback_reason": forced,
                "roi_input_hash": _roi_input_hash(_frame_id(row), candidate_rois),
            }
            roi_stream.write(json.dumps(roi_record, allow_nan=False) + "\n")
            frame_result = _infer_full_frame(
                model, dataset.idx2label, image_tensor, (frame_h, frame_w)
            )
            frame_record = {
                "frame_order_index": source_order,
                "frame_id": _frame_id(row),
                "video_id": video_id,
                "frame_index": frame_index,
                "image": row["image"],
                "frame_hw": [frame_h, frame_w],
                **frame_result,
            }
            full_stream.write(json.dumps(clean(frame_record), allow_nan=False) + "\n")
            tracked = tracker.update(frame_result["detections"], (frame_h, frame_w))
            next_rois = _tracker_rois(tracked, (frame_h, frame_w))
            if (source_order + 1) % 100 == 0:
                full_stream.flush()
                roi_stream.flush()
                print(f"Cached {source_order + 1}/{len(source_rows)} source frames", flush=True)

    if len(selected_rows) != sum(1 for _ in _read_jsonl(full_path)):
        raise RuntimeError("Full-detection cache row count differs from selected manifest")
    metadata = {
        **provenance,
        "scope": scope,
        "scope_frames": len(selected_rows),
        "scope_video_count": len({str(row["video_id"]) for row in selected_rows}),
        "model_input_hw": list(map(int, config["dataset_params"]["im_size"]))
        if isinstance(config["dataset_params"]["im_size"], (list, tuple))
        else [
            int(config["dataset_params"]["im_size"]),
            int(config["dataset_params"]["im_size"]),
        ],
        "preprocessing_config": {
            "transform_name": config["dataset_params"].get("transform_name"),
            "dataset": config["train_params"]["dataset"],
            "model_input_size": config["dataset_params"]["im_size"],
        },
        "scope_manifest_sha256": _json_hash([
            {
                "frame_order_index": selected_source_order[_frame_id(row)],
                "frame_id": _frame_id(row),
                "image": row["image"],
            }
            for row in selected_rows
        ]),
        "full_detection_cache_sha256": _sha256(full_path),
        "tracker_roi_cache_sha256": _sha256(roi_path),
        "cache_generation_cost_coefficients": {
            "K_ms": float(profile["K_ms"]),
            "c_ms_per_pixel": float(profile["c_ms_per_pixel"]),
        },
    }
    _write_json_exclusive(cache_dir / "cache_metadata.json", metadata)
    print(
        f"Created immutable {scope} caches: {len(selected_rows)} frames, "
        f"{metadata['scope_video_count']} videos",
        flush=True,
    )


def _load_caches(output_root, scope, model_name=DEFAULT_MODEL_NAME):
    cache_dir = Path(output_root) / "cache" / scope
    metadata_path = cache_dir / "cache_metadata.json"
    full_path = cache_dir / "full_detections.jsonl"
    roi_path = cache_dir / "tracker_rois.jsonl"
    missing = [path for path in (metadata_path, full_path, roi_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {scope} cache artifact: {missing[0]}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("model") != model_name:
        raise ValueError(
            f"{scope} cache model {metadata.get('model')!r} does not match "
            f"requested model {model_name!r}"
        )
    if metadata.get("tracker_type") != "StaticPaddingTracker":
        raise ValueError(f"{scope} cache was not generated with the Stage 4 tracker")
    if metadata.get("tracker_parameters", {}).get("hold_last_for_frames") != 0:
        raise ValueError(f"{scope} tracker cache does not use Stage 4's no-hold policy")
    if _sha256(full_path) != metadata["full_detection_cache_sha256"]:
        raise ValueError(f"Full-detection cache checksum mismatch: {full_path}")
    if _sha256(roi_path) != metadata["tracker_roi_cache_sha256"]:
        raise ValueError(f"Tracker ROI cache checksum mismatch: {roi_path}")
    full_rows = _read_jsonl(full_path)
    roi_rows = _read_jsonl(roi_path)
    if len(full_rows) != metadata["scope_frames"] or len(roi_rows) != len(full_rows):
        raise ValueError(f"{scope} cache row count does not match metadata")
    for full, roi in zip(full_rows, roi_rows):
        if (
            full["frame_id"] != roi["frame_id"]
            or full["frame_order_index"] != roi["frame_order_index"]
        ):
            raise ValueError("Full-detection and tracker ROI caches are not frame-aligned")
        if roi["roi_input_hash"] != _roi_input_hash(
            roi["frame_id"], roi["candidate_rois_xyxy"]
        ):
            raise ValueError(f"Invalid per-frame ROI identity hash: {roi['frame_id']}")
    return full_rows, roi_rows, metadata


def _scale_model_box(box, tensor_hw, frame_hw):
    tensor_h, tensor_w = tensor_hw
    frame_h, frame_w = frame_hw
    x1, y1, x2, y2 = map(float, box)
    return [
        max(0, min(frame_w, int(math.floor(x1 * frame_w / tensor_w)))),
        max(0, min(frame_h, int(math.floor(y1 * frame_h / tensor_h)))),
        max(0, min(frame_w, int(math.ceil(x2 * frame_w / tensor_w)))),
        max(0, min(frame_h, int(math.ceil(y2 * frame_h / tensor_h)))),
    ]


def _scale_model_boxes(boxes, tensor_hw, frame_hw):
    return [_scale_model_box(box, tensor_hw, frame_hw) for box in boxes]


def _effective_shape(im_tensor, frame_hw, roi_grid):
    tensor_h, tensor_w = map(int, im_tensor.shape[-2:])
    frame_h, frame_w = frame_hw

    def effective_shape(model_rect):
        original_roi = _convert_rois_between_spaces(
            [list(map(int, model_rect))],
            (tensor_w, tensor_h),
            (frame_w, frame_h),
        )[0]
        crop_tensor, _ = convert_crop_to_input_tensor(
            im_tensor=im_tensor,
            crop=original_roi,
            original_image_size=(frame_h, frame_w),
            roi_grid=roi_grid,
        )
        return tuple(map(int, crop_tensor.shape[-2:]))

    return effective_shape


def _black_filled_packed_tensor(image_hwc, pack_result):
    tensor_h, tensor_w = image_hwc.shape[:2]
    mean = IMAGENET_MEAN[:, 0, 0].cpu().numpy()
    std = IMAGENET_STD[:, 0, 0].cpu().numpy()
    black = ((np.zeros(3, dtype=np.float32) - mean) / std).astype(np.float32)
    packed = np.empty((*pack_result.canvas_hw, 3), dtype=np.float32)
    packed[:] = black
    for tile in pack_result.tiles:
        sx1, sy1, sx2, sy2 = tile.source_box
        dx1, dy1, dx2, dy2 = tile.destination_box
        packed[dy1:dy2, dx1:dx2] = image_hwc[sy1:sy2, sx1:sx2]
    return torch.from_numpy(packed.transpose(2, 0, 1).copy()).unsqueeze(0)


def _gt_coverage(gt, segments, frame_hw):
    frame_h, frame_w = frame_hw
    gt_boxes = [box for boxes in gt.values() for box in boxes]
    if not gt_boxes:
        return {"gt_count": 0, "fully_covered": 0, "covered_90_percent": 0}
    full_count = 0
    coverage_90 = 0
    for raw_box in gt_boxes:
        gx1, gy1, gx2, gy2 = map(float, raw_box)
        gx1, gx2 = max(0.0, gx1), min(float(frame_w), gx2)
        gy1, gy2 = max(0.0, gy1), min(float(frame_h), gy2)
        area = max(0.0, gx2 - gx1) * max(0.0, gy2 - gy1)
        full = False
        best_fraction = 0.0
        for sx1, sy1, sx2, sy2 in segments:
            if sx1 <= gx1 and sy1 <= gy1 and sx2 >= gx2 and sy2 >= gy2:
                full = True
            intersection = max(0.0, min(gx2, sx2) - max(gx1, sx1)) * max(
                0.0, min(gy2, sy2) - max(gy1, sy1)
            )
            if area > 0:
                best_fraction = max(best_fraction, intersection / area)
        full_count += int(full)
        coverage_90 += int(best_fraction >= 0.9)
    return {
        "gt_count": len(gt_boxes),
        "fully_covered": full_count,
        "covered_90_percent": coverage_90,
    }


def _process_method(
    method,
    model,
    idx2label,
    image_tensor,
    full_row,
    roi_row,
    coefficients,
    nms_iou,
    model_name=DEFAULT_MODEL_NAME,
):
    frame_h, frame_w = map(int, full_row["frame_hw"])
    tensor_h, tensor_w = map(int, image_tensor.shape[-2:])
    roi_grid = _model_roi_grid(model_name)
    frame_hw = (frame_h, frame_w)
    tensor_hw = (tensor_h, tensor_w)
    candidates = [list(map(int, roi)) for roi in roi_row["candidate_rois_xyxy"]]
    cache_inference_s = float(full_row["inference_s"])
    cache_postprocess_s = float(full_row["postprocess_s"])
    if method == "FULL":
        return {
            "detections": full_row["detections"],
            "segments_used_xyxy": [[0, 0, frame_w, frame_h]],
            "method_segments_xyxy": [[0, 0, frame_w, frame_h]],
            "candidate_roi_count": len(candidates),
            "method_segment_count": 1,
            "detector_calls": 1,
            "executed_network_forwards": 0,
            "tensor_shapes_hw": [[tensor_h, tensor_w]],
            "tensor_pixels": tensor_h * tensor_w,
            "roi_formation_s": 0.0,
            "packing_s": 0.0,
            "preprocessing_s": 0.0,
            "inference_s": cache_inference_s,
            "postprocess_s": cache_postprocess_s,
            "fallback_reason": "",
            "packed_rejected_count": 0,
            "cost_decisions": [],
        }

    if roi_row["forced_full_frame"]:
        return _cached_full_fallback(
            full_row,
            frame_hw,
            tensor_hw,
            len(candidates),
            roi_row["forced_fallback_reason"],
            0.0,
            0.0,
            [],
        )

    model_rois = _convert_rois_between_spaces(
        candidates, (frame_w, frame_h), (tensor_w, tensor_h)
    )
    formation_start = time.perf_counter()
    segments_model = model_rois
    cost_decisions = []
    segment_cost = None
    effective_shape = None
    if method == "OVERLAP":
        segments_model = overlap_only_chips(model_rois, tensor_hw)
    elif method == "FCG":
        priority = build_priority_map(
            model_rois, tensor_hw, cell_size=FOCUSCHIP_PARAMS["cell_size"]
        )
        result = generate_focus_chips(
            priority,
            tensor_hw,
            cell_size=FOCUSCHIP_PARAMS["cell_size"],
            threshold=FOCUSCHIP_PARAMS["threshold"],
            dilation_size=FOCUSCHIP_PARAMS["dilation_size"],
            min_chip_cells=FOCUSCHIP_PARAMS["min_chip_cells"],
        )
        segments_model = [list(box) for box in result.chips]
    elif method in {"CA", "FULL-TECH"}:
        merger = run_pilot.AffineCostMerger(coefficients)
        effective_shape = _effective_shape(image_tensor, frame_hw, roi_grid=roi_grid)
        segments_model = merger(model_rois, effective_shape=effective_shape)
        cost_decisions = merger.decisions
        if method == "FULL-TECH":
            segment_cost = sum(
                run_pilot._cost_ms(effective_shape(box), coefficients)
                for box in segments_model
            )
            full_cost = run_pilot._cost_ms((tensor_h, tensor_w), coefficients)
            if segment_cost >= full_cost:
                return _cached_full_fallback(
                    full_row,
                    frame_hw,
                    tensor_hw,
                    len(candidates),
                    "cost_prefers_full_frame",
                    time.perf_counter() - formation_start,
                    0.0,
                    cost_decisions,
                    segment_cost_ms=segment_cost,
                    full_cost_ms=full_cost,
                )
    roi_formation_s = time.perf_counter() - formation_start

    if method.startswith("PAD-"):
        canvas_size = int(method.split("-", 1)[1])
        if canvas_size % roi_grid:
            raise ValueError(
                f"PAD-{canvas_size} canvas is incompatible with {model_name}'s "
                f"stride-{roi_grid} input grid"
            )
        preprocessing_start = time.perf_counter()
        image_hwc = image_tensor[0].detach().cpu().permute(1, 2, 0).numpy()
        preprocessing_s = time.perf_counter() - preprocessing_start
        packing_start = time.perf_counter()
        packed = pack_rois(
            image_hwc,
            model_rois,
            canvas_hw=(canvas_size, canvas_size),
        )
        packing_s = time.perf_counter() - packing_start
        if not packed.success:
            return _cached_full_fallback(
                full_row,
                frame_hw,
                tensor_hw,
                len(candidates),
                f"pad_packing:{packed.reason}",
                roi_formation_s,
                packing_s,
                cost_decisions,
                preprocessing_s=preprocessing_s,
                packing=packed.metadata(),
            )
        preprocessing_start = time.perf_counter()
        packed_tensor = _black_filled_packed_tensor(image_hwc, packed)
        packed_tensor = packed_tensor.float()
        preprocessing_s += time.perf_counter() - preprocessing_start
        inference_start = time.perf_counter()
        _, output = run_model_inference(model, packed_tensor)
        inference_s = time.perf_counter() - inference_start
        post_start = time.perf_counter()
        packed_detections = tensor_to_detection_list(
            output[0], idx2label, canvas_size, canvas_size
        )
        mapped, rejected = remap_packed_detections(
            packed_detections,
            packed.tiles,
            model_hw=tensor_hw,
            frame_hw=frame_hw,
        )
        detections = merge_detections_nms(mapped, nms_iou)
        detections = [
            detection for detection in detections
            if float(detection["confidence"]) >= stage4.QUALITY_CONFIDENCE
        ]
        postprocess_s = time.perf_counter() - post_start
        source_segments = _scale_model_boxes(
            [tile.source_box for tile in packed.tiles], tensor_hw, frame_hw
        )
        return {
            "detections": detections,
            "segments_used_xyxy": source_segments,
            "method_segments_xyxy": source_segments,
            "candidate_roi_count": len(candidates),
            "method_segment_count": len(packed.tiles),
            "detector_calls": 1,
            "executed_network_forwards": 1,
            "tensor_shapes_hw": [[canvas_size, canvas_size]],
            "tensor_pixels": canvas_size * canvas_size,
            "roi_formation_s": roi_formation_s,
            "packing_s": packing_s,
            "preprocessing_s": preprocessing_s,
            "inference_s": inference_s,
            "postprocess_s": postprocess_s,
            "fallback_reason": "",
            "packed_rejected_count": len(rejected),
            "packed_rejected": rejected,
            "packing": packed.metadata(),
            "cost_decisions": cost_decisions,
        }

    if not segments_model:
        return _cached_full_fallback(
            full_row,
            frame_hw,
            tensor_hw,
            len(candidates),
            "empty_method_segments",
            roi_formation_s,
            0.0,
            cost_decisions,
        )

    preprocessing_s = 0.0
    inference_s = 0.0
    postprocess_s = 0.0
    detections = []
    source_segments = []
    tensor_shapes = []
    for segment in segments_model:
        source_crop = _convert_rois_between_spaces(
            [list(map(int, segment))], (tensor_w, tensor_h), (frame_w, frame_h)
        )[0]
        preprocess_start = time.perf_counter()
        crop_tensor, snapped = convert_crop_to_input_tensor(
            im_tensor=image_tensor,
            crop=source_crop,
            original_image_size=(frame_h, frame_w),
            roi_grid=roi_grid,
        )
        preprocessing_s += time.perf_counter() - preprocess_start
        source_segments.append(snapped)
        tensor_shapes.append(list(map(int, crop_tensor.shape[-2:])))
        inference_start = time.perf_counter()
        _, output = run_model_inference(model, crop_tensor.unsqueeze(0).float())
        inference_s += time.perf_counter() - inference_start
        post_start = time.perf_counter()
        local = tensor_to_detection_list(
            output[0],
            idx2label,
            snapped[2] - snapped[0],
            snapped[3] - snapped[1],
            offset_xy=(snapped[0], snapped[1]),
        )
        detections.extend(local)
        postprocess_s += time.perf_counter() - post_start
    post_start = time.perf_counter()
    detections = merge_detections_nms(detections, nms_iou)
    detections = [
        detection for detection in detections
        if float(detection["confidence"]) >= stage4.QUALITY_CONFIDENCE
    ]
    postprocess_s += time.perf_counter() - post_start
    return {
        "detections": detections,
        "segments_used_xyxy": source_segments,
        "method_segments_xyxy": _scale_model_boxes(segments_model, tensor_hw, frame_hw),
        "candidate_roi_count": len(candidates),
        "method_segment_count": len(segments_model),
        "detector_calls": len(segments_model),
        "executed_network_forwards": len(segments_model),
        "tensor_shapes_hw": tensor_shapes,
        "tensor_pixels": sum(height * width for height, width in tensor_shapes),
        "roi_formation_s": roi_formation_s,
        "packing_s": 0.0,
        "preprocessing_s": preprocessing_s,
        "inference_s": inference_s,
        "postprocess_s": postprocess_s,
        "fallback_reason": "",
        "packed_rejected_count": 0,
        "cost_decisions": cost_decisions,
        "segment_cost_ms": segment_cost,
    }


def _cached_full_fallback(
    full_row,
    frame_hw,
    tensor_hw,
    candidate_count,
    reason,
    roi_formation_s,
    packing_s,
    cost_decisions,
    **extra,
):
    frame_h, frame_w = frame_hw
    tensor_h, tensor_w = tensor_hw
    return {
        "detections": full_row["detections"],
        "segments_used_xyxy": [[0, 0, frame_w, frame_h]],
        "method_segments_xyxy": [],
        "candidate_roi_count": candidate_count,
        "method_segment_count": 0,
        "detector_calls": 1,
        "executed_network_forwards": 0,
        "tensor_shapes_hw": [[tensor_h, tensor_w]],
        "tensor_pixels": tensor_h * tensor_w,
        "roi_formation_s": roi_formation_s,
        "packing_s": packing_s,
        "preprocessing_s": 0.0,
        "inference_s": float(full_row["inference_s"]),
        "postprocess_s": float(full_row["postprocess_s"]),
        "fallback_reason": reason,
        "packed_rejected_count": 0,
        "cost_decisions": cost_decisions,
        **extra,
    }


def _geometry(boxes, frame_hw):
    frame_h, frame_w = frame_hw
    diagonal = math.hypot(frame_w, frame_h)
    widths, heights, areas, aspects, centers = [], [], [], [], []
    for x1, y1, x2, y2 in boxes:
        width, height = max(0.0, x2 - x1), max(0.0, y2 - y1)
        if width <= 0 or height <= 0:
            continue
        widths.append(width)
        heights.append(height)
        areas.append(width * height)
        aspects.append(width / height)
        centers.append(((x1 + x2) / 2 / frame_w, (y1 + y2) / 2 / frame_h))
    nearest_distances = []
    for index, center in enumerate(centers):
        distances = [
            math.hypot(center[0] - other[0], center[1] - other[1])
            for other_index, other in enumerate(centers)
            if other_index != index
        ]
        if distances:
            nearest_distances.append(min(distances))
    return {
        "count": len(widths),
        "mean_area_pixels": float(np.mean(areas)) if areas else None,
        "median_area_pixels": float(np.median(areas)) if areas else None,
        "mean_aspect_ratio": float(np.mean(aspects)) if aspects else None,
        "mean_width_pixels": float(np.mean(widths)) if widths else None,
        "mean_height_pixels": float(np.mean(heights)) if heights else None,
        "mean_center_x_normalized": (
            float(np.mean([center[0] for center in centers])) if centers else None
        ),
        "mean_center_y_normalized": (
            float(np.mean([center[1] for center in centers])) if centers else None
        ),
        "mean_nearest_roi_center_distance_normalized": (
            float(np.mean(nearest_distances)) if nearest_distances else None
        ),
        "mean_nearest_roi_center_distance_pixels": (
            float(np.mean(nearest_distances) * diagonal) if nearest_distances else None
        ),
    }


def _aggregate_geometry(frame_geometry):
    fields = (
        "mean_area_pixels",
        "median_area_pixels",
        "mean_aspect_ratio",
        "mean_center_x_normalized",
        "mean_center_y_normalized",
        "mean_nearest_roi_center_distance_normalized",
        "mean_nearest_roi_center_distance_pixels",
    )
    result = {
        "num_frames": len(frame_geometry),
        "total_regions": sum(item["count"] for item in frame_geometry),
        "mean_regions_per_frame": (
            float(np.mean([item["count"] for item in frame_geometry]))
            if frame_geometry else None
        ),
    }
    for field in fields:
        values = [item[field] for item in frame_geometry if item[field] is not None]
        result[f"mean_frame_{field}"] = float(np.mean(values)) if values else None
    return result


def _detection_geometry_shift(reference, candidate, frame_hw):
    frame_h, frame_w = frame_hw
    diagonal = math.hypot(frame_w, frame_h)
    by_class = {}
    for detection in candidate:
        by_class.setdefault(str(detection["class"]), []).append(detection["bbox"])
    distances = []
    matched = 0
    for detection in reference:
        boxes = by_class.get(str(detection["class"]), [])
        if not boxes:
            continue
        x1, y1, x2, y2 = detection["bbox"]
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        nearest_index = min(
            range(len(boxes)),
            key=lambda index: math.hypot(
                center[0] - (boxes[index][0] + boxes[index][2]) / 2,
                center[1] - (boxes[index][1] + boxes[index][3]) / 2,
            ),
        )
        box = boxes.pop(nearest_index)
        distance = math.hypot(
            center[0] - (box[0] + box[2]) / 2,
            center[1] - (box[1] + box[3]) / 2,
        )
        distances.append(distance)
        matched += 1
    return {
        "matched_same_class_detections": matched,
        "mean_center_shift_pixels": float(np.mean(distances)) if distances else None,
        "mean_center_shift_normalized_by_diagonal": (
            float(np.mean(distances) / diagonal) if distances and diagonal else None
        ),
    }


def _evaluate_predictions(predictions, targets, difficult):
    thresholds = np.linspace(0.5, 0.95, 10)
    values = [
        compute_map(predictions, targets, iou_threshold=float(threshold), difficult=difficult)
        for threshold in thresholds
    ]
    return {
        "mAP50": float(values[0][0]),
        "mAP50_95": float(np.mean([value[0] for value in values])),
        "recall50": float(values[0][2]),
    }


def _subset_indices(name, rows, nonforced_mask, pilot_keys):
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
        return [index for index, allowed in enumerate(nonforced_mask) if allowed]
    raise ValueError(f"Unknown evaluation slice: {name}")


def _run_modes(
    output_root,
    scope,
    source_rows,
    pilot_rows,
    profile,
    smoke_videos,
    subset_manifest_path=None,
    model_name=DEFAULT_MODEL_NAME,
):
    methods = _methods_for_model(model_name)
    full_cache, roi_cache, cache_metadata = _load_caches(
        output_root, scope, model_name
    )
    cached_orders = {record["frame_order_index"] for record in full_cache}
    selected_rows = [
        row for order, row in enumerate(source_rows) if order in cached_orders
    ]
    if len(selected_rows) != len(full_cache):
        raise ValueError("Source manifest selection does not match cache frame orders")
    subset_document = None
    if subset_manifest_path is not None:
        ca_frames_path = Path(output_root) / "evaluation" / "ca_frames.jsonl"
        if not ca_frames_path.is_file():
            raise FileNotFoundError(
                f"Missing CA source log for target-subset validation: {ca_frames_path}"
            )
        subset_document = load_subset_document(
            subset_manifest_path,
            source_rows,
            cache_metadata["source_manifest_sha256"],
            tracker_roi_cache_sha256=cache_metadata["tracker_roi_cache_sha256"],
            ca_frames_sha256=_sha256(ca_frames_path),
            expected_model=model_name,
        )
        selected_rows, full_cache, roi_cache = filter_rows_to_subset(
            selected_rows, full_cache, roi_cache, subset_document
        )
    model, dataset, config = _load_model(model_name)
    _warm_model(model, profile)
    indices = _manifest_dataset_indices(dataset, config, selected_rows)
    loader = DataLoader(Subset(dataset, indices), batch_size=1, shuffle=False, num_workers=0)
    nms_iou = float(
        config.get("benchmark_params", {}).get("inference", {}).get("nms_iou", NMS_IOU)
    )
    if abs(nms_iou - NMS_IOU) > 1e-12:
        raise ValueError(f"Frozen detector NMS threshold changed from {NMS_IOU}: {nms_iou}")
    coefficients = {
        "K_ms": float(profile["K_ms"]),
        "c_ms_per_pixel": float(profile["c_ms_per_pixel"]),
    }
    root = Path(output_root)
    run_label = scope
    if subset_document is not None:
        subset_id = subset_document["subset_id"]
        run_dir = root / f"evaluation_subset_{subset_id}"
        run_label = f"subset {subset_id}"
    else:
        run_dir = root / ("smoke" if scope == "smoke" else "evaluation")
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing {run_label} results: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    predictions_by_method = {method: [] for method in methods}
    targets, difficult = [], []
    rows_by_method = {method: [] for method in methods}
    source_rows_used = []
    nonforced_mask = []
    full_by_method = {}
    output_streams = {}
    for method in methods:
        output_streams[method] = (run_dir / f"{method.lower().replace('-', '_')}_frames.jsonl").open(
            "x", encoding="utf-8"
        )

    try:
        with torch.inference_mode():
            for frame_number, (batch, source_row, full_row, roi_row) in enumerate(
                zip(loader, selected_rows, full_cache, roi_cache), start=1
            ):
                if (
                    _frame_id(source_row) != full_row["frame_id"]
                    or _frame_id(source_row) != roi_row["frame_id"]
                ):
                    raise ValueError("Evaluation frame and immutable cache IDs do not align")
                image_tensor, target_batch, _fname = batch
                frame_h, frame_w = map(int, full_row["frame_hw"])
                gt, diff = extract_gt_for_map(
                    target_batch, dataset.idx2label, frame_w, frame_h
                )
                source_rows_used.append(source_row)
                targets.append(gt)
                difficult.append(diff)
                nonforced_mask.append(not roi_row["forced_full_frame"])
                tensor_h, tensor_w = map(int, image_tensor.shape[-2:])

                for method in methods:
                    method_start = time.perf_counter()
                    result = _process_method(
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
                    coverage = _gt_coverage(
                        gt, result["segments_used_xyxy"], (frame_h, frame_w)
                    )
                    component_time = (
                        result["roi_formation_s"]
                        + result["packing_s"]
                        + result["preprocessing_s"]
                        + result["inference_s"]
                        + result["postprocess_s"]
                    )
                    elapsed = max(component_time, time.perf_counter() - method_start)
                    frame_record = {
                        "frame_order_index": full_row["frame_order_index"],
                        "frame_id": full_row["frame_id"],
                        "video_id": full_row["video_id"],
                        "frame_index": full_row["frame_index"],
                        "method": method,
                        "target_subset_id": (
                            subset_document["subset_id"]
                            if subset_document is not None else None
                        ),
                        "source_roi_cache_sha256": cache_metadata["tracker_roi_cache_sha256"],
                        "roi_input_hash": roi_row["roi_input_hash"],
                        "forced_full_frame": roi_row["forced_full_frame"],
                        "common_forced_fallback_reason": roi_row["forced_fallback_reason"],
                        "fallback_reason": result["fallback_reason"],
                        "candidate_roi_count": result["candidate_roi_count"],
                        "method_segment_count": result["method_segment_count"],
                        "segments_used_xyxy": result["segments_used_xyxy"],
                        "method_segments_xyxy": result["method_segments_xyxy"],
                        "detections": result["detections"],
                        "detector_calls": result["detector_calls"],
                        "executed_network_forwards": result["executed_network_forwards"],
                        "tensor_shapes_hw": result["tensor_shapes_hw"],
                        "tensor_pixels": result["tensor_pixels"],
                        "tensor_pixels_over_full_frame_input": (
                            result["tensor_pixels"] / (tensor_h * tensor_w)
                        ),
                        "gt_count": coverage["gt_count"],
                        "gt_fully_covered_by_one_segment": coverage["fully_covered"],
                        "gt_covered_at_least_90_percent_by_one_segment": coverage[
                            "covered_90_percent"
                        ],
                        "roi_formation_s": result["roi_formation_s"],
                        "packing_s": result["packing_s"],
                        "preprocessing_s": result["preprocessing_s"],
                        "inference_s": result["inference_s"],
                        "postprocess_s": result["postprocess_s"],
                        "total_latency_s": elapsed,
                        "packed_rejected_count": result["packed_rejected_count"],
                        "packed_rejected": result.get("packed_rejected", []),
                        "packing": result.get("packing"),
                        "cost_candidate_evaluations": len(result["cost_decisions"]),
                        "positive_cost_candidate_evaluations": sum(
                            bool(decision["merged"])
                            for decision in result["cost_decisions"]
                        ),
                        "segment_cost_ms": result.get("segment_cost_ms"),
                    }
                    output_streams[method].write(
                        json.dumps(clean(frame_record), allow_nan=False) + "\n"
                    )
                    predictions_by_method[method].append(
                        _map_predictions(result["detections"])
                    )
                    rows_by_method[method].append(frame_record)
                if frame_number % 25 == 0:
                    for stream in output_streams.values():
                        stream.flush()
                    print(
                        f"Evaluated {frame_number}/{len(selected_rows)} {run_label} frames",
                        flush=True,
                    )
    finally:
        for stream in output_streams.values():
            stream.close()

    for index in range(len(source_rows_used)):
        identities = {
            rows_by_method[method][index]["roi_input_hash"] for method in methods
        }
        source_caches = {
            rows_by_method[method][index]["source_roi_cache_sha256"] for method in methods
        }
        if len(identities) != 1 or len(source_caches) != 1:
            raise RuntimeError(
                f"Methods received different shared ROI inputs at "
                f"{rows_by_method['FULL'][index]['frame_id']}"
            )

    pilot_keys = {
        (str(row["video_id"]), int(row["frame_index"])) for row in pilot_rows
    }
    slices = ("all", "calibration", "final_candidate", "non_forced_roi")
    summary_rows = []
    geometry = {}
    for method in methods:
        method_summary = {}
        predictions = predictions_by_method[method]
        for slice_name in slices:
            indexes = _subset_indices(slice_name, source_rows_used, nonforced_mask, pilot_keys)
            if not indexes:
                method_summary[slice_name] = {"num_frames": 0}
                continue
            selected_predictions = [predictions[index] for index in indexes]
            selected_targets = [targets[index] for index in indexes]
            selected_difficult = [difficult[index] for index in indexes]
            selected_rows_method = [rows_by_method[method][index] for index in indexes]
            total_s = sum(float(row["total_latency_s"]) for row in selected_rows_method)
            tensor_area = sum(int(row["tensor_pixels"]) for row in selected_rows_method)
            full_area = sum(
                int(full_cache[index]["model_input_hw"][0])
                * int(full_cache[index]["model_input_hw"][1])
                for index in indexes
            )
            gt_total = sum(int(row["gt_count"]) for row in selected_rows_method)
            fully_covered = sum(
                int(row["gt_fully_covered_by_one_segment"])
                for row in selected_rows_method
            )
            coverage90 = sum(
                int(row["gt_covered_at_least_90_percent_by_one_segment"])
                for row in selected_rows_method
            )
            fps = len(indexes) / total_s if total_s > 0 else None
            method_summary[slice_name] = {
                **_evaluate_predictions(
                    selected_predictions, selected_targets, selected_difficult
                ),
                "num_frames": len(indexes),
                "total_time_s": total_s,
                "FPS_total": fps,
                "latency_mean_ms": float(
                    np.mean([row["total_latency_s"] for row in selected_rows_method]) * 1000
                ),
                "latency_median_ms": float(
                    np.median([row["total_latency_s"] for row in selected_rows_method]) * 1000
                ),
                "latency_p95_ms": float(
                    np.percentile(
                        [row["total_latency_s"] for row in selected_rows_method], 95
                    ) * 1000
                ),
                "detector_calls": sum(
                    int(row["detector_calls"]) for row in selected_rows_method
                ),
                "executed_network_forwards": sum(
                    int(row["executed_network_forwards"]) for row in selected_rows_method
                ),
                "mean_candidate_rois": float(
                    np.mean([row["candidate_roi_count"] for row in selected_rows_method])
                ),
                "mean_method_segments": float(
                    np.mean([row["method_segment_count"] for row in selected_rows_method])
                ),
                "tensor_pixels_over_full_frame_input": (
                    tensor_area / full_area if full_area else None
                ),
                "gt_full_coverage": fully_covered / gt_total if gt_total else None,
                "gt_90_percent_coverage": coverage90 / gt_total if gt_total else None,
                "roi_formation_s": sum(
                    float(row["roi_formation_s"]) for row in selected_rows_method
                ),
                "packing_s": sum(float(row["packing_s"]) for row in selected_rows_method),
                "preprocessing_s": sum(
                    float(row["preprocessing_s"]) for row in selected_rows_method
                ),
                "inference_s": sum(float(row["inference_s"]) for row in selected_rows_method),
                "postprocess_s": sum(
                    float(row["postprocess_s"]) for row in selected_rows_method
                ),
                "fallback_reasons": dict(Counter(
                    row["fallback_reason"]
                    for row in selected_rows_method
                    if row["fallback_reason"]
                )),
                "mean_detection_count": float(
                    np.mean([sum(len(values) for values in pred.values()) for pred in selected_predictions])
                ),
                "cost_candidate_evaluations": sum(
                    int(row["cost_candidate_evaluations"])
                    for row in selected_rows_method
                ),
                "positive_cost_candidate_evaluations": sum(
                    int(row["positive_cost_candidate_evaluations"])
                    for row in selected_rows_method
                ),
            }
            summary_rows.append({
                "method": method,
                "slice": slice_name,
                **method_summary[slice_name],
            })

        full_geometry = {}
        for slice_name in slices:
            indexes = _subset_indices(slice_name, source_rows_used, nonforced_mask, pilot_keys)
            candidates = []
            segments = []
            for index in indexes:
                frame_hw = tuple(map(int, full_cache[index]["frame_hw"]))
                candidates.extend(
                    _geometry(
                        roi_cache[index]["candidate_rois_xyxy"], frame_hw
                    ) for _ in [0]
                )
                segments.append(
                    _geometry(
                        rows_by_method[method][index]["segments_used_xyxy"], frame_hw
                    )
                )
            full_geometry[slice_name] = {
                "roi_cache_candidate_geometry": _aggregate_geometry(candidates),
                "method_segment_geometry": _aggregate_geometry(segments),
            }
        geometry[method] = full_geometry

    comparison_rows = []
    summary_by_key = {(row["method"], row["slice"]): row for row in summary_rows}
    for slice_name in slices:
        full = summary_by_key.get(("FULL", slice_name), {})
        none = summary_by_key.get(("NONE", slice_name), {})
        for method in methods:
            row = summary_by_key.get((method, slice_name), {})
            compared = {"method": method, "slice": slice_name}
            for baseline_name, baseline in (("FULL", full), ("NONE", none)):
                for metric in (
                    "mAP50",
                    "mAP50_95",
                    "recall50",
                    "FPS_total",
                    "total_time_s",
                    "tensor_pixels_over_full_frame_input",
                    "gt_full_coverage",
                    "gt_90_percent_coverage",
                    "mean_detection_count",
                ):
                    value = row.get(metric)
                    reference = baseline.get(metric)
                    compared[f"{metric}_delta_vs_{baseline_name}"] = (
                        value - reference
                        if isinstance(value, (int, float))
                        and isinstance(reference, (int, float))
                        else None
                    )
                    compared[f"{metric}_relative_delta_vs_{baseline_name}"] = (
                        (value - reference) / abs(reference)
                        if isinstance(value, (int, float))
                        and isinstance(reference, (int, float))
                        and reference != 0
                        else None
                    )
            comparison_rows.append(compared)

    detection_rows = []
    full_predictions = predictions_by_method["FULL"]
    for slice_name in slices:
        indexes = _subset_indices(slice_name, source_rows_used, nonforced_mask, pilot_keys)
        for method in methods:
            shifts = []
            full_count = 0
            method_count = 0
            matched = 0
            for index in indexes:
                full_detections = rows_by_method["FULL"][index]["detections"]
                method_detections = rows_by_method[method][index]["detections"]
                full_count += len(full_detections)
                method_count += len(method_detections)
                frame_hw = tuple(map(int, full_cache[index]["frame_hw"]))
                shift = _detection_geometry_shift(
                    full_detections, method_detections, frame_hw
                )
                matched += shift["matched_same_class_detections"]
                if shift["mean_center_shift_pixels"] is not None:
                    shifts.append(shift)
            detection_rows.append({
                "method": method,
                "slice": slice_name,
                "num_frames": len(indexes),
                "full_detection_count": full_count,
                "method_detection_count": method_count,
                "detection_count_delta": method_count - full_count,
                "matched_same_class_detections": matched,
                "mean_center_shift_pixels": (
                    float(np.mean([row["mean_center_shift_pixels"] for row in shifts]))
                    if shifts else None
                ),
                "mean_center_shift_normalized_by_diagonal": (
                    float(np.mean([
                        row["mean_center_shift_normalized_by_diagonal"] for row in shifts
                    ])) if shifts else None
                ),
            })

    subset_summary = (
        {key: value for key, value in subset_document.items() if key != "frames"}
        if subset_document is not None else None
    )
    _write_json_exclusive(run_dir / "summary.json", {
        "methods": {method: {
            slice_name: next(
                (row for row in summary_rows if row["method"] == method and row["slice"] == slice_name),
                {"num_frames": 0},
            )
            for slice_name in slices
        } for method in methods},
        "cache_metadata": cache_metadata,
        "evaluation_scope": (
            "fixed pair-evaluation target frames with full-stream cached context"
            if subset_document is not None else scope
        ),
        "target_subset": subset_summary,
        "model": model_name,
        "method_order": list(methods),
        "timing_note": (
            "Full-frame fallback uses the shared full-detection cache and its measured "
            "inference latency. Offline cache construction is excluded. For target-subset "
            "runs, reported FPS is conditional on target frames and excludes upstream "
            "sequence-context processing."
        ),
        "roi_cache_identity_verified": True,
        "open_loop_limit": (
            "This compares independent per-frame outputs under shared full-frame "
            "StaticPaddingTracker "
            "ROI history; it does not estimate closed-loop error accumulation."
        ),
    })
    _write_json_exclusive(run_dir / "geometry_summary.json", geometry)
    _write_csv_exclusive(run_dir / "summary.csv", summary_rows)
    _write_csv_exclusive(run_dir / "comparison_vs_full_and_none.csv", comparison_rows)
    _write_csv_exclusive(run_dir / "detection_geometry_vs_full.csv", detection_rows)
    print(f"Completed {scope} method evaluation: {run_dir}", flush=True)


def _map_predictions(detections):
    predictions = {}
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        predictions.setdefault(str(detection["class"]), []).append(
            [float(x1), float(y1), float(x2), float(y2), float(detection["confidence"])]
        )
    return predictions


def _write_csv_exclusive(path, rows):
    path = Path(path)
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(clean(rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        required=True,
        choices=("calibrate", "cache", "smoke", "evaluate", "evaluate-subset"),
    )
    parser.add_argument(
        "--model",
        choices=SUPPORTED_MODELS,
        default=DEFAULT_MODEL_NAME,
        help="Frozen Stage 4 detector to evaluate; output/cache provenance stays model-specific.",
    )
    parser.add_argument(
        "--scope", choices=("smoke", "full"), default="smoke",
        help="Cache scope; used by --phase cache.",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke-videos", type=int, default=3)
    parser.add_argument(
        "--subset-manifest",
        type=Path,
        help="Fixed frame-ID subset manifest; required by --phase evaluate-subset.",
    )
    args = parser.parse_args(argv)
    if args.output_dir is None:
        default_dir = (
            "02_controlled"
            if args.model == DEFAULT_MODEL_NAME
            else f"02_{args.model}"
        )
        args.output_dir = ROOT / "outputs" / "roi_ablation" / default_dir
    output_root = args.output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    source_rows, pilot_rows, final_rows, provenance, profile = _load_inputs(
        output_root,
        require_profile=args.phase != "calibrate",
        model_name=args.model,
    )
    if args.phase == "calibrate":
        device_dir = _cost_profile_path(output_root).parent
        if _cost_profile_path(output_root).exists():
            raise FileExistsError(
                f"Refusing to overwrite calibration profile: {_cost_profile_path(output_root)}"
            )
        profile_records = stage4._profile_models(
            run_pilot,
            device_dir,
            DEVICE_LABEL,
            pilot_rows,
            [args.model],
            repetitions=8,
        )
        if len(profile_records) != 1 or profile_records[0]["model"] != args.model:
            raise RuntimeError(
                "Calibration did not produce exactly one valid selected-model profile; "
                f"inspect {device_dir / 'cost_calibration_errors.json'}"
            )
        print(
            f"Created provenance-matched calibration profile: {_cost_profile_path(output_root)}",
            flush=True,
        )
        return
    if args.phase == "cache":
        _build_caches(
            output_root,
            args.scope,
            source_rows,
            provenance,
            profile,
            args.smoke_videos,
            model_name=args.model,
        )
        return
    if args.phase == "smoke":
        full_cache, roi_cache, _metadata = _load_caches(
            output_root, "smoke", args.model
        )
        if len({row["video_id"] for row in full_cache}) < args.smoke_videos:
            raise ValueError("Smoke cache contains fewer than the requested full sequences")
        if len(full_cache) != len(roi_cache):
            raise ValueError("Smoke cache detection and ROI counts differ")
        _run_modes(
            output_root,
            "smoke",
            source_rows,
            pilot_rows,
            profile,
            args.smoke_videos,
            model_name=args.model,
        )
        return
    if args.phase == "evaluate-subset":
        if args.subset_manifest is None:
            raise ValueError("--subset-manifest is required for --phase evaluate-subset")
        _load_caches(output_root, "full", args.model)
        _run_modes(
            output_root,
            "full",
            source_rows,
            pilot_rows,
            profile,
            args.smoke_videos,
            subset_manifest_path=args.subset_manifest,
            model_name=args.model,
        )
        return
    _load_caches(output_root, "full", args.model)
    _run_modes(
        output_root,
        "full",
        source_rows,
        pilot_rows,
        profile,
        args.smoke_videos,
        model_name=args.model,
    )


if __name__ == "__main__":
    main()
