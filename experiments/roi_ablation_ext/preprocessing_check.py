"""Phase 2: FULL-frame-only preprocessing check on the calibration sequences.

Question answered: how should a 1920x1080 / 640x480 MOT17 frame be turned into a
stride-32 YOLO input at long side 320 / 640? Only the FULL (no-ROI) detector runs
here; no ROI method is involved, and only calibration sequences are read.

Variants (all share the same antialiased bilinear resampler, except ``native``):
  stretch     aspect-preserving, long side exact, short side snapped to stride 32
              (<= ~7% anisotropic stretch). Primary candidate: ROI crops are plain
              tensor slices, so no padding offsets are needed.
  squash      resize to L x L (strong anisotropic distortion). Sensitivity only.
  letterbox   aspect-exact resize + centered grey (114) padding to a multiple of 32.
  native      Ultralytics' own numpy pipeline (cv2 letterbox). Pipeline-sanity
              reference only; not a candidate for the ROI pipeline.

Pre-declared decision rule (written before looking at any result): keep ``stretch``
unless ``letterbox`` beats it by more than 0.01 absolute mAP50 on the pooled
calibration set AND on each calibration sequence. The decision is recorded in
``decision.json``; it is not applied automatically.

Detections are stored in original-frame pixel coordinates, GT is scored with the
ignore-aware evaluator (``evaluation.evaluate_with_ignores``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.mot17 import CALIBRATION_SEQUENCES, Mot17Dataset  # noqa: E402
from experiments.roi_ablation_ext.detector import (  # noqa: E402
    DEFAULT_WEIGHTS,
    CocoPersonDetector,
    model_provenance,
)
from experiments.roi_ablation_ext.evaluation import evaluate_with_ignores  # noqa: E402

DEFAULT_DATA_ROOT = Path(os.environ.get("MOT17_ROOT", r"E:\Datasets\MOT17\train"))
DEFAULT_MANIFEST = ROOT / "outputs" / "roi_ablation_ext" / "mot17" / "manifest" / "frames.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "roi_ablation_ext" / "mot17" / "02_preprocessing_check"
LETTERBOX_FILL = 114.0 / 255.0
ALL_VARIANTS = ("stretch", "squash", "letterbox", "native")
DECISION_MARGIN = 0.01


# ---------------------------------------------------------------------------
# Preprocessing variants (pure functions, unit-tested)
# ---------------------------------------------------------------------------

def _resize(rgb_u8: torch.Tensor, height: int, width: int) -> torch.Tensor:
    resized = TF.resize(
        rgb_u8, [height, width], interpolation=InterpolationMode.BILINEAR, antialias=True
    )
    return resized.float() / 255.0


def squash_tensor(rgb_u8: torch.Tensor, long_side: int) -> torch.Tensor:
    return _resize(rgb_u8, long_side, long_side)


def letterbox_tensor(
    rgb_u8: torch.Tensor, long_side: int, stride: int = 32, fill: float = LETTERBOX_FILL
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Aspect-exact resize, centered padding to stride multiples.

    Returns the padded CHW float tensor and the geometry needed to map boxes back.
    """
    height, width = int(rgb_u8.shape[-2]), int(rgb_u8.shape[-1])
    scale = long_side / float(max(height, width))
    new_h = max(1, int(round(height * scale)))
    new_w = max(1, int(round(width * scale)))
    padded_h = int(math.ceil(new_h / stride) * stride)
    padded_w = int(math.ceil(new_w / stride) * stride)
    top = (padded_h - new_h) // 2
    left = (padded_w - new_w) // 2
    canvas = torch.full((3, padded_h, padded_w), float(fill), dtype=torch.float32)
    canvas[:, top:top + new_h, left:left + new_w] = _resize(rgb_u8, new_h, new_w)
    geometry = {
        "scale_x": new_w / float(width),
        "scale_y": new_h / float(height),
        "left": left,
        "top": top,
        "padded_hw": (padded_h, padded_w),
        "content_hw": (new_h, new_w),
    }
    return canvas, geometry


def letterbox_boxes_to_original(
    boxes_px: torch.Tensor, geometry: Dict[str, Any], original_hw: Tuple[int, int]
) -> torch.Tensor:
    """Map xyxy boxes in letterboxed-input pixels back to original-frame pixels."""
    if boxes_px.numel() == 0:
        return boxes_px.reshape(0, 4)
    boxes = boxes_px.clone().float()
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - geometry["left"]) / geometry["scale_x"]
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - geometry["top"]) / geometry["scale_y"]
    height, width = original_hw
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, height)
    return boxes


# ---------------------------------------------------------------------------
# Running one variant on one frame
# ---------------------------------------------------------------------------

def _empty() -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.zeros((0, 4)), torch.zeros((0,))


def _detect_tensor(detector: CocoPersonDetector, tensor: torch.Tensor):
    _, outputs = detector(tensor.unsqueeze(0))
    output = outputs[0]
    return output["boxes"], output["scores"]  # normalized xyxy w.r.t. the tensor


def run_variant(
    variant: str,
    detector: CocoPersonDetector,
    stretch_tensor: torch.Tensor,
    original_rgb_u8: torch.Tensor,
    long_side: int,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
    """Return (boxes_px_original, scores, model_input_hw)."""
    height, width = int(original_rgb_u8.shape[-2]), int(original_rgb_u8.shape[-1])
    scale = torch.tensor([width, height, width, height], dtype=torch.float32)
    if variant == "stretch":
        boxes, scores = _detect_tensor(detector, stretch_tensor)
        return boxes * scale, scores, tuple(stretch_tensor.shape[-2:])
    if variant == "squash":
        tensor = squash_tensor(original_rgb_u8, long_side)
        boxes, scores = _detect_tensor(detector, tensor)
        return boxes * scale, scores, tuple(tensor.shape[-2:])
    if variant == "letterbox":
        tensor, geometry = letterbox_tensor(original_rgb_u8, long_side)
        boxes, scores = _detect_tensor(detector, tensor)
        padded_h, padded_w = geometry["padded_hw"]
        boxes_px = boxes * torch.tensor([padded_w, padded_h, padded_w, padded_h], dtype=torch.float32)
        mapped = letterbox_boxes_to_original(boxes_px, geometry, (height, width))
        return mapped, scores, (padded_h, padded_w)
    if variant == "native":
        bgr = original_rgb_u8.flip(0).permute(1, 2, 0).contiguous().numpy()
        boxes, scores = detector.predict_native(bgr, long_side)
        return boxes, scores, (0, 0)
    raise ValueError(f"Unknown variant: {variant}")


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _detections_dict(boxes: torch.Tensor, scores: torch.Tensor) -> Dict[str, List]:
    rows = [
        [float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(s)]
        for b, s in zip(boxes.tolist(), scores.tolist())
    ]
    return {"person": rows}


def _gt_dicts(targets: Dict[str, Any]) -> Tuple[Dict[str, List], Dict[str, List]]:
    height, width = targets["orig_size"]
    scale = torch.tensor([width, height, width, height], dtype=torch.float32)
    boxes = (targets["bboxes"] * scale).tolist()
    return {"person": boxes}, {"person": [int(v) for v in targets["difficult"].tolist()]}


def score_variants(records: Dict[str, Dict[str, list]]) -> Dict[str, Any]:
    """records[variant] = {'det': [...], 'gt': [...], 'difficult': [...], 'video': [...]}"""
    summary: Dict[str, Any] = {}
    for variant, data in records.items():
        entry: Dict[str, Any] = {
            "pooled": evaluate_with_ignores(data["det"], data["gt"], data["difficult"]),
            "per_sequence": {},
        }
        for video in sorted(set(data["video"])):
            idx = [i for i, v in enumerate(data["video"]) if v == video]
            entry["per_sequence"][video] = evaluate_with_ignores(
                [data["det"][i] for i in idx],
                [data["gt"][i] for i in idx],
                [data["difficult"][i] for i in idx],
            )
        summary[variant] = entry
    return summary


def decide(summary: Dict[str, Any], margin: float = DECISION_MARGIN) -> Dict[str, Any]:
    if "stretch" not in summary or "letterbox" not in summary:
        return {"decision": "undetermined", "reason": "stretch and letterbox both required"}
    stretch, letterbox = summary["stretch"], summary["letterbox"]
    pooled_gain = letterbox["pooled"]["mAP50"] - stretch["pooled"]["mAP50"]
    per_sequence_gain = {
        video: letterbox["per_sequence"][video]["mAP50"] - stretch["per_sequence"][video]["mAP50"]
        for video in stretch["per_sequence"]
    }
    letterbox_wins = pooled_gain > margin and all(g > margin for g in per_sequence_gain.values())
    return {
        "rule": f"letterbox must beat stretch by > {margin} mAP50 pooled and on every calibration sequence",
        "pooled_mAP50_gain_letterbox_minus_stretch": pooled_gain,
        "per_sequence_mAP50_gain": per_sequence_gain,
        "decision": "letterbox" if letterbox_wins else "stretch",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def run_check(
    long_side: int,
    variants: Sequence[str],
    manifest: Path,
    data_root: Path,
    weights: Path,
    output_dir: Path,
    max_frames_per_sequence: int = 0,
    threads: int = 8,
) -> Dict[str, Any]:
    torch.set_num_threads(threads)
    dataset = Mot17Dataset(manifest, data_root, long_side, splits=["calibration"])
    allowed = list(range(len(dataset)))
    if max_frames_per_sequence > 0:
        # evenly spaced subsample per sequence (smoke runs)
        by_video: Dict[str, List[int]] = {}
        for index in range(len(dataset)):
            by_video.setdefault(dataset.images_info[index]["video_id"], []).append(index)
        allowed = []
        for indices in by_video.values():
            step = max(1, len(indices) // max_frames_per_sequence)
            allowed.extend(indices[::step][:max_frames_per_sequence])
        allowed.sort()

    output_dir.mkdir(parents=True, exist_ok=False)
    detector = CocoPersonDetector(weights).eval()
    records = {v: {"det": [], "gt": [], "difficult": [], "video": []} for v in variants}
    latency = {v: 0.0 for v in variants}
    stream_paths = {v: output_dir / f"detections_{v}.jsonl" for v in variants}
    streams = {v: stream_paths[v].open("x", encoding="utf-8") for v in variants}
    started = time.perf_counter()
    try:
        for count, index in enumerate(allowed, 1):
            tensor, targets, _ = dataset[index]
            info = dataset.images_info[index]
            gt, difficult = _gt_dicts(targets)
            for variant in variants:
                tic = time.perf_counter()
                boxes, scores, input_hw = run_variant(
                    variant, detector, tensor, targets["orig_frame_rgb_u8"], long_side
                )
                latency[variant] += time.perf_counter() - tic
                det = _detections_dict(boxes, scores)
                records[variant]["det"].append(det)
                records[variant]["gt"].append(gt)
                records[variant]["difficult"].append(difficult)
                records[variant]["video"].append(info["video_id"])
                streams[variant].write(json.dumps({
                    "video_id": info["video_id"],
                    "frame_index": info["frame_index"],
                    "input_hw": list(input_hw),
                    "detections": [[round(v, 2) for v in row] for row in det["person"]],
                }) + "\n")
            if count % 100 == 0 or count == len(allowed):
                print(f"[L{long_side}] {count}/{len(allowed)} frames "
                      f"({time.perf_counter() - started:.0f}s)", flush=True)
    finally:
        for stream in streams.values():
            stream.close()

    summary = score_variants(records)
    for variant in variants:
        summary[variant]["mean_inference_ms_incl_preprocessing"] = (
            1000.0 * latency[variant] / max(1, len(allowed))
        )
    decision = decide(summary)
    meta = {
        "long_side": long_side,
        "variants": list(variants),
        "frames": len(allowed),
        "sequences": sorted(set(records[variants[0]]["video"])),
        "max_frames_per_sequence": max_frames_per_sequence,
        "calibration_only": True,
        "sequences_expected": list(CALIBRATION_SEQUENCES),
        "model": model_provenance(weights),
        "git_commit": _git_commit(),
        "threads": threads,
        "python": sys.version.split()[0],
        "wall_seconds": time.perf_counter() - started,
        "note": "Latency here includes preprocessing and is for relative comparison only.",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"summary": summary, "decision": decision, "meta": meta}


def _print_report(long_side: int, result: Dict[str, Any]) -> None:
    summary = result["summary"]
    print(f"\n=== long side {long_side} ({result['meta']['frames']} frames) ===")
    header = f"{'variant':10s} {'scope':10s} {'mAP50':>7s} {'mAP50:95':>9s} {'recall50':>9s}"
    print(header)
    for variant, entry in summary.items():
        rows = [("pooled", entry["pooled"])] + list(entry["per_sequence"].items())
        for scope, metrics in rows:
            print(f"{variant:10s} {scope:10s} {metrics['mAP50']:7.4f} "
                  f"{metrics['mAP50_95']:9.4f} {metrics['recall50']:9.4f}")
        print(f"{variant:10s} {'ms/frame':10s} {entry['mean_inference_ms_incl_preprocessing']:7.1f}")
    print("decision:", json.dumps(result["decision"], indent=2))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--long-sides", type=int, nargs="+", default=[320, 640])
    parser.add_argument("--variants", nargs="+", default=list(ALL_VARIANTS), choices=ALL_VARIANTS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-frames-per-sequence", type=int, default=0,
                        help="0 = all frames; otherwise evenly spaced subsample (smoke runs)")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SSD_CPU_THREADS", 8)))
    args = parser.parse_args(argv)
    for long_side in args.long_sides:
        result = run_check(
            long_side, args.variants, args.manifest, args.data_root, args.weights,
            args.output_dir / f"L{long_side}", args.max_frames_per_sequence, args.threads,
        )
        _print_report(long_side, result)


if __name__ == "__main__":
    main()
