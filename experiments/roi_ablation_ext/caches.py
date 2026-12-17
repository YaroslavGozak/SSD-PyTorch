"""Immutable full-detection and tracker-ROI caches for the MOT17 ablation.

Row formats intentionally match the frozen Stage 02 caches so that its per-method
processing (``stage02_runner._process_method``) can be reused unchanged:

``full_detections.jsonl``  frame_order_index, frame_id, video_id, frame_index,
    image, frame_hw, detections[{bbox,class,confidence}], inference_s,
    postprocess_s, model_input_hw
``<roi_config>/tracker_rois.jsonl``  frame_order_index, frame_id, video_id,
    frame_index, candidate_rois_xyxy, candidate_roi_count, forced_full_frame,
    forced_fallback_reason, roi_input_hash

The expensive part (full-frame detector run) is cached once per (profile, scope).
ROI caches are derived from it per (operational confidence, padding) without any
model call, because the StaticPaddingTracker only consumes full-frame detections:
open-loop ROIs for frame t come from the full-frame detections of frame t-1.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.mot17 import Mot17Dataset  # noqa: E402
from experiments.cpu_pilot import run_pilot  # noqa: E402
from experiments.roi_ablation import stage02_runner as stage02  # noqa: E402
from experiments.roi_ablation_ext.detector import CocoPersonDetector, model_provenance  # noqa: E402
from experiments.roi_ablation_ext.profiles import Profile  # noqa: E402
from tools.benchmarks.video_artifacts import clean  # noqa: E402
from tools.helpers.pipeline import run_model_inference  # noqa: E402
from tools.trackers.static_padding_tracker import StaticPaddingTracker  # noqa: E402

TRACKER_TYPE = "StaticPaddingTracker"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def write_json_exclusive(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(clean(value), stream, indent=2, allow_nan=False)
        stream.write("\n")


def roi_config_name(conf: float, padding: int) -> str:
    return f"rois_c{conf:.2f}_p{int(padding)}"


# ---------------------------------------------------------------------------
# Full-frame detection cache (runs the detector)
# ---------------------------------------------------------------------------

def build_full_cache(
    profile: Profile,
    dataset: Mot17Dataset,  # or any subclass (VisDroneVidDataset)
    detector: CocoPersonDetector,
    cache_dir: Path,
    scope: str,
    weights: Path,
    manifest: Path,
    warmup: int = 3,
) -> Path:
    cache_dir = Path(cache_dir)
    full_path = cache_dir / "full_detections.jsonl"
    if full_path.exists():
        raise FileExistsError(f"Refusing to overwrite immutable cache: {full_path}")
    cache_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for input_hw in sorted({tuple(info["input_hw"]) for info in dataset.images_info}):
            batch = torch.zeros((1, 3, *input_hw), dtype=torch.float32)
            for _ in range(warmup):
                run_model_inference(detector, batch)

        with full_path.open("x", encoding="utf-8") as stream:
            for order, index in enumerate(range(len(dataset))):
                tensor, targets, _ = dataset[index]
                info = dataset.images_info[index]
                frame_hw = tuple(int(v) for v in targets["orig_size"])
                result = stage02._infer_full_frame(
                    detector, dataset.idx2label, tensor.unsqueeze(0).float(), frame_hw
                )
                record = {
                    "frame_order_index": order,
                    "frame_id": f"{info['video_id']}:{int(info['frame_index'])}",
                    "video_id": info["video_id"],
                    "frame_index": int(info["frame_index"]),
                    "image": info["image"],
                    "frame_hw": list(frame_hw),
                    **result,
                }
                stream.write(json.dumps(clean(record), allow_nan=False) + "\n")
                if (order + 1) % 200 == 0:
                    stream.flush()
                    print(f"[{profile.name}/{scope}] cached {order + 1}/{len(dataset)} frames",
                          flush=True)

    rows = read_jsonl(full_path)
    metadata = {
        "profile": profile.name,
        "long_side": profile.long_side,
        "scope": scope,
        "frames": len(rows),
        "sequences": list(dict.fromkeys(row["video_id"] for row in rows)),
        "model_input_hw_by_video": {
            video: list(next(r["model_input_hw"] for r in rows if r["video_id"] == video))
            for video in dict.fromkeys(row["video_id"] for row in rows)
        },
        "full_detection_cache_sha256": sha256_file(full_path),
        "manifest": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "model": model_provenance(weights, getattr(detector, "coco_to_label", None)),
        "evaluation_confidence": stage02.stage4.QUALITY_CONFIDENCE,
        "nms_iou": stage02.NMS_IOU,
        "runtime": run_pilot._runtime_environment(),
        "python": platform.python_version(),
        "git_commit": git_commit(),
        "ground_truth_used_for_roi_generation": False,
    }
    write_json_exclusive(cache_dir / "full_cache_metadata.json", metadata)
    return full_path


def load_full_cache(cache_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    cache_dir = Path(cache_dir)
    metadata = json.loads((cache_dir / "full_cache_metadata.json").read_text(encoding="utf-8"))
    full_path = cache_dir / "full_detections.jsonl"
    if sha256_file(full_path) != metadata["full_detection_cache_sha256"]:
        raise ValueError(f"Full-detection cache checksum mismatch: {full_path}")
    rows = read_jsonl(full_path)
    if len(rows) != metadata["frames"]:
        raise ValueError("Full-detection cache row count does not match metadata")
    return rows, metadata


# ---------------------------------------------------------------------------
# Tracker ROI cache (no model call)
# ---------------------------------------------------------------------------

def derive_roi_rows(
    full_rows: Sequence[Dict[str, Any]], operational_conf: float, padding: int
) -> List[Dict[str, Any]]:
    """Open-loop ROIs: detections of frame t-1 (full frame) -> candidate ROIs of frame t."""
    roi_rows: List[Dict[str, Any]] = []
    tracker = None
    current_video = None
    next_rois: List[List[int]] = []
    for row in full_rows:
        frame_hw = tuple(int(v) for v in row["frame_hw"])
        input_hw = tuple(int(v) for v in row["model_input_hw"])
        if row["video_id"] != current_video:
            current_video = row["video_id"]
            tracker = StaticPaddingTracker(
                pad_x=int(padding), pad_y=int(padding), conf_det_min=float(operational_conf),
                model_input_size=input_hw, hold_last_for_frames=0,
            )
            next_rois = []
        candidates = [list(roi) for roi in next_rois]
        forced = stage02._fallback_reason(candidates, row["frame_index"])
        roi_rows.append({
            "frame_order_index": row["frame_order_index"],
            "frame_id": row["frame_id"],
            "video_id": row["video_id"],
            "frame_index": row["frame_index"],
            "candidate_rois_xyxy": candidates,
            "candidate_roi_count": len(candidates),
            "forced_full_frame": bool(forced),
            "forced_fallback_reason": forced,
            "roi_input_hash": stage02._roi_input_hash(row["frame_id"], candidates),
        })
        tracked = tracker.update(row["detections"], frame_hw)
        next_rois = stage02._tracker_rois(tracked, frame_hw)
    return roi_rows


def write_roi_cache(
    cache_dir: Path, full_metadata: Dict[str, Any], full_rows: Sequence[Dict[str, Any]],
    operational_conf: float, padding: int,
) -> Path:
    config_dir = Path(cache_dir) / roi_config_name(operational_conf, padding)
    roi_path = config_dir / "tracker_rois.jsonl"
    if roi_path.exists():
        raise FileExistsError(f"Refusing to overwrite immutable ROI cache: {roi_path}")
    config_dir.mkdir(parents=True, exist_ok=True)
    rows = derive_roi_rows(full_rows, operational_conf, padding)
    with roi_path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    write_json_exclusive(config_dir / "roi_metadata.json", {
        "tracker_type": TRACKER_TYPE,
        "tracker_parameters": {
            "pad_x": int(padding), "pad_y": int(padding),
            "conf_det_min": float(operational_conf), "hold_last_for_frames": 0,
            "padding_unit": "model-input pixels (scaled to frame space per sequence)",
        },
        "operational_conf": float(operational_conf),
        "padding": int(padding),
        "keyframe_interval": stage02.KEY_FRAME_INTERVAL,
        "frames": len(rows),
        "tracker_roi_cache_sha256": sha256_file(roi_path),
        "full_detection_cache_sha256": full_metadata["full_detection_cache_sha256"],
        "open_loop": True,
        "ground_truth_used_for_roi_generation": False,
    })
    return config_dir


def load_roi_cache(
    config_dir: Path, full_rows: Sequence[Dict[str, Any]], full_metadata: Dict[str, Any]
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    config_dir = Path(config_dir)
    metadata = json.loads((config_dir / "roi_metadata.json").read_text(encoding="utf-8"))
    roi_path = config_dir / "tracker_rois.jsonl"
    if sha256_file(roi_path) != metadata["tracker_roi_cache_sha256"]:
        raise ValueError(f"Tracker ROI cache checksum mismatch: {roi_path}")
    if metadata["full_detection_cache_sha256"] != full_metadata["full_detection_cache_sha256"]:
        raise ValueError("ROI cache was derived from a different full-detection cache")
    rows = read_jsonl(roi_path)
    if len(rows) != len(full_rows):
        raise ValueError("ROI cache and full-detection cache differ in length")
    for full, roi in zip(full_rows, rows):
        if full["frame_id"] != roi["frame_id"] or full["frame_order_index"] != roi["frame_order_index"]:
            raise ValueError("Full-detection and tracker ROI caches are not frame-aligned")
        if roi["roi_input_hash"] != stage02._roi_input_hash(roi["frame_id"], roi["candidate_rois_xyxy"]):
            raise ValueError(f"Invalid per-frame ROI identity hash: {roi['frame_id']}")
    return rows, metadata
