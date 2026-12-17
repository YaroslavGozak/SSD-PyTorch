"""Phase 7.0: read-only audit of VisDrone2019-VID before the split is frozen.

Per sequence: frame size, native-capped model input per profile, object counts per
project class (scored / ignored), density, box-size distribution in native and in
model-input pixels, ignore-region and occlusion rates, and an estimate of camera motion
(global translation between frames ``--motion-step`` apart via phase correlation on a
downscaled grayscale frame). Nothing here runs a detector; nothing is tuned.

Writes ``<out>/audit.json`` and ``<out>/camera_motion.json`` (read by the manifest builder).

    python -m experiments.roi_ablation_ext.visdrone_audit
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.mot17 import native_capped_long_side, stride_aligned_hw  # noqa: E402
from dataset.visdrone_vid import (  # noqa: E402
    GtPolicy,
    PROCESSING_SIZE,
    PROJECT_CLASSES,
    list_sequences,
    load_sequence_frames,
    sequence_images,
)

DEFAULT_ROOT = Path(os.environ.get("VISDRONE_ROOT", r"E:\Datasets\VisDrone2019-VID-val"))
DEFAULT_IMAGES = Path(os.environ.get("VISDRONE_DOWNSAMPLED_ROOT", r"E:\Datasets\VisDrone2019-VID-val-1344x756"))
DEFAULT_OUT = ROOT / "outputs" / "roi_ablation_ext" / "visdrone" / "00_audit"
PROFILE_LONG_SIDES = (640, 960, 1344)  # 1344 = native processing size
# Camera label from the global translation (fraction of frame width per frame, measured
# between frames ``--motion-step`` apart): "static" when the median is below the first
# threshold AND the 90th percentile below the second (hovering throughout), "moving" when
# the median is above the first threshold, otherwise "mixed" (hovering with pan bursts).
STATIC_MEDIAN_SHIFT = 0.0015
STATIC_P90_SHIFT = 0.004


def camera_motion(root: Path, sequence: str, step: int, max_pairs: int) -> Dict[str, Any]:
    paths = sequence_images(root, sequence)
    pairs = list(range(0, len(paths) - step, max(1, (len(paths) - step) // max_pairs)))
    shifts = []
    for first in pairs:
        gray = []
        for index in (first, first + step):
            image = cv2.imread(str(paths[index]), cv2.IMREAD_GRAYSCALE)
            scale = 320.0 / image.shape[1]
            small = cv2.resize(image, (320, int(round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
            gray.append(np.float32(small))
        window = cv2.createHanningWindow(gray[0].shape[::-1], cv2.CV_32F)
        (dx, dy), _response = cv2.phaseCorrelate(gray[0], gray[1], window)
        shifts.append(float(np.hypot(dx, dy)) / 320.0 / step)  # frame-widths per frame
    shifts = np.asarray(shifts)
    median, p90 = float(np.median(shifts)), float(np.percentile(shifts, 90))
    if median >= STATIC_MEDIAN_SHIFT:
        label = "moving"
    else:
        label = "static" if p90 < STATIC_P90_SHIFT else "mixed"
    return {
        "pairs": len(shifts),
        "step_frames": step,
        "median_shift_frame_widths_per_frame": median,
        "p90_shift_frame_widths_per_frame": p90,
        "label": label,
    }


def box_stats(frames, width: int, height: int) -> Dict[str, Any]:
    scored = [g for f in frames for g in f["gt"] if g[4] == 0]
    if not scored:
        return {}
    heights = np.array([g[3] - g[1] for g in scored])
    widths = np.array([g[2] - g[0] for g in scored])
    per_frame = np.array([sum(1 for g in f["gt"] if g[4] == 0) for f in frames])
    out: Dict[str, Any] = {
        "scored_per_frame_mean": float(per_frame.mean()),
        "scored_per_frame_p10_p50_p90": [float(np.percentile(per_frame, q)) for q in (10, 50, 90)],
        "frames_with_no_scored_gt": int((per_frame == 0).sum()),
        "native_height_px_p10_p50_p90": [float(np.percentile(heights, q)) for q in (10, 50, 90)],
        "native_width_px_p10_p50_p90": [float(np.percentile(widths, q)) for q in (10, 50, 90)],
        "box_area_fraction_of_frame_median": float(np.median(heights * widths) / (width * height)),
    }
    for long_side in PROFILE_LONG_SIDES:
        cap = native_capped_long_side((height, width), long_side)
        in_h, in_w = stride_aligned_hw((height, width), cap)
        scale = in_w / width if width >= height else in_h / height
        out[f"L{long_side}"] = {
            "input_hw": [in_h, in_w],
            "scale_vs_native": float(scale),
            "median_box_height_px": float(np.median(heights) * scale),
            "fraction_height_below_8px": float((heights * scale < 8).mean()),
            "fraction_height_below_16px": float((heights * scale < 16).mean()),
            "fraction_height_below_32px": float((heights * scale < 32).mean()),
        }
    ignore = [g for f in frames for g in f["gt"] if g[4] != 0]
    if ignore:
        area = np.array([(g[2] - g[0]) * (g[3] - g[1]) for g in ignore])
        out["ignore_boxes"] = len(ignore)
        out["ignore_area_per_frame_fraction_mean"] = float(area.sum() / len(frames) / (width * height))
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT, help="official annotations")
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGES, help="frames at the processing size")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--motion-step", type=int, default=5)
    parser.add_argument("--motion-pairs", type=int, default=40)
    args = parser.parse_args(argv)

    policy = GtPolicy()
    audit: Dict[str, Any] = {"gt_policy": policy.to_dict(), "classes": PROJECT_CLASSES, "sequences": {}}
    motion: Dict[str, Any] = {}
    for sequence in list_sequences(args.data_root):
        info, frames, stats = load_sequence_frames(
            args.data_root, sequence, policy, image_root=args.image_root, target_size=PROCESSING_SIZE)
        entry = {**info, **stats, **box_stats(frames, info["width"], info["height"])}
        motion[sequence] = camera_motion(args.image_root, sequence, args.motion_step, args.motion_pairs)
        entry["camera"] = motion[sequence]
        audit["sequences"][sequence] = entry
        print(f"{sequence}: {info['width']}x{info['height']} {info['length']} frames, "
              f"scored/frame {entry.get('scored_per_frame_mean', 0):.1f}, "
              f"camera {motion[sequence]['label']} "
              f"({motion[sequence]['median_shift_frame_widths_per_frame']:.4f} w/frame)", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (args.output_dir / "camera_motion.json").write_text(json.dumps(motion, indent=2), encoding="utf-8")
    print(f"Wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
