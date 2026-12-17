"""Watch the COCO yolo26n FULL-frame detector against MOT17 GT, one resolution at a time.

Runs the detector frame by frame on the calibration sequences (MOT17-09, MOT17-10
by default) with the chosen long side (320 or 640), using the same stretch
preprocessing as the experiment, and draws GT and detections on the original frame.

Colors (BGR on screen):
  green      scored GT that was found (matched by a detection at IoU >= 0.5)
  yellow     scored GT that was MISSED (thick box)
  magenta    low-visibility GT (ignore region)
  orange     distractor / non-pedestrian ignore region
  blue       detection matched to a scored GT (true positive)
  red        detection with no GT match (false positive)
  grey       unmatched detection that overlaps an ignore region (not counted)

The match counts in the banner are for the displayed score threshold only
(``--conf``, default 0.25); mAP in the experiment uses every detection >= 0.01.

Examples (run each resolution separately):
    python -m experiments.roi_ablation_ext.render_detections_video --long-side 320 --show
    python -m experiments.roi_ablation_ext.render_detections_video --long-side 640 --save
Live window keys: q quit, space pause/resume, n next sequence, . step one frame (paused).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.mot17 import CALIBRATION_SEQUENCES, Mot17Dataset  # noqa: E402
from experiments.roi_ablation_ext.detector import DEFAULT_WEIGHTS, CocoPersonDetector  # noqa: E402
from experiments.roi_ablation_ext.evaluation import classify_detections  # noqa: E402
from experiments.roi_ablation_ext.preprocessing_check import run_variant  # noqa: E402
from experiments.roi_ablation_ext.profiles import PROFILES  # noqa: E402

DEFAULT_MANIFEST = ROOT / "outputs" / "roi_ablation_ext" / "mot17" / "manifest" / "frames.jsonl"
DEFAULT_DATA_ROOT = Path(os.environ.get("MOT17_ROOT", r"E:\Datasets\MOT17\train"))
DEFAULT_OUTPUT = ROOT / "outputs" / "roi_ablation_ext" / "mot17" / "detection_videos"

GREEN, YELLOW, MAGENTA = (60, 220, 60), (0, 230, 255), (220, 60, 220)
ORANGE, BLUE, RED, GREY = (0, 140, 255), (255, 150, 0), (40, 40, 255), (150, 150, 150)
IGNORE_COLORS = {1: ORANGE, 2: MAGENTA, 3: GREY}


def _rect(image, box, scale, color, thickness):
    p1 = (int(round(box[0] * scale)), int(round(box[1] * scale)))
    p2 = (int(round(box[2] * scale)), int(round(box[3] * scale)))
    cv2.rectangle(image, p1, p2, color, thickness)
    return p1


def draw_frame(
    original_rgb_u8: torch.Tensor,
    gt_boxes: np.ndarray,
    gt_ignore_code: np.ndarray,
    det_boxes: np.ndarray,
    det_scores: np.ndarray,
    status: Sequence[str],
    gt_found: np.ndarray,
    width: int,
    banner: str,
    show_scores: bool = True,
):
    frame = original_rgb_u8.flip(0).permute(1, 2, 0).contiguous().numpy()  # RGB CHW -> BGR HWC
    scale = width / float(frame.shape[1])
    image = cv2.resize(frame, (width, int(round(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    for box, code, found in zip(gt_boxes, gt_ignore_code, gt_found):
        if code == 0:
            _rect(image, box, scale, GREEN if found else YELLOW, 1 if found else 2)
        else:
            _rect(image, box, scale, IGNORE_COLORS.get(int(code), GREY), 1)
    for box, score, state in zip(det_boxes, det_scores, status):
        color = {"tp": BLUE, "fp": RED, "ignored": GREY}[state]
        p1 = _rect(image, box, scale, color, 1)
        if show_scores and state != "ignored":
            cv2.putText(image, f"{score:.2f}", (p1[0], max(10, p1[1] - 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.33, color, 1, cv2.LINE_AA)
    cv2.rectangle(image, (0, 0), (image.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(image, banner, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (255, 255, 255), 1, cv2.LINE_AA)
    return image


def _gt_arrays(targets) -> Tuple[np.ndarray, np.ndarray]:
    height, width = targets["orig_size"]
    scale = torch.tensor([width, height, width, height], dtype=torch.float32)
    boxes = (targets["bboxes"] * scale).numpy().reshape(-1, 4)
    return boxes, targets["ignore_code"].numpy()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--long-side", type=int, required=True, choices=sorted(PROFILES))
    parser.add_argument("--sequences", nargs="+", default=list(CALIBRATION_SEQUENCES))
    parser.add_argument("--conf", type=float, default=0.25, help="display threshold only")
    parser.add_argument("--stride", type=int, default=1, help="process every Nth frame")
    parser.add_argument("--max-frames", type=int, default=0, help="per sequence; 0 = all")
    parser.add_argument("--width", type=int, default=1280, help="display/video width in pixels")
    parser.add_argument("--show", action="store_true", help="live window (no file)")
    parser.add_argument("--save", action="store_true", help="write mp4 files")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SSD_CPU_THREADS", 8)))
    args = parser.parse_args(argv)
    if not args.show and not args.save:
        args.save = True  # a video file is the default
    unknown = set(args.sequences) - set(CALIBRATION_SEQUENCES)
    if unknown:
        raise SystemExit(f"Only calibration sequences are allowed here, got {sorted(unknown)}")

    torch.set_num_threads(args.threads)
    detector = CocoPersonDetector(args.weights, conf_threshold=0.01).eval()
    dataset = Mot17Dataset(args.manifest, args.data_root, args.long_side, splits=["calibration"],
                           sequences=args.sequences)
    by_video: Dict[str, List[int]] = {}
    for index, info in enumerate(dataset.images_info):
        by_video.setdefault(info["video_id"], []).append(index)
    if args.save:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    quit_all = False
    for video_id in args.sequences:
        indices = by_video[video_id][:: max(1, args.stride)]
        if args.max_frames:
            indices = indices[: args.max_frames]
        writer = None
        totals = {"tp": 0, "fp": 0, "fn": 0}
        paused = False
        for position, index in enumerate(indices):
            tensor, targets, _ = dataset[index]
            info = dataset.images_info[index]
            tic = time.perf_counter()
            boxes, scores, input_hw = run_variant(
                "stretch", detector, tensor, targets["orig_frame_rgb_u8"], args.long_side)
            infer_ms = 1000.0 * (time.perf_counter() - tic)
            keep = scores >= args.conf
            det_boxes, det_scores = boxes[keep].numpy().reshape(-1, 4), scores[keep].numpy()
            gt_boxes, gt_code = _gt_arrays(targets)
            status, gt_found = classify_detections(det_boxes, det_scores, gt_boxes, gt_code)
            tp, fp = status.count("tp"), status.count("fp")
            fn = int(((gt_code == 0) & ~gt_found).sum())
            totals["tp"] += tp
            totals["fp"] += fp
            totals["fn"] += fn
            banner = (f"{video_id} f{info['frame_index']:04d} [{info['camera']}] "
                      f"in={input_hw[1]}x{input_hw[0]} {infer_ms:.0f}ms conf>={args.conf:g} "
                      f"TP={tp} FP={fp} FN={fn}")
            image = draw_frame(targets["orig_frame_rgb_u8"], gt_boxes, gt_code, det_boxes,
                               det_scores, status, gt_found, args.width, banner)
            if args.save:
                if writer is None:
                    out = args.output_dir / f"{video_id}_L{args.long_side}_detections.mp4"
                    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"),
                                             float(info["fps"]) / max(1, args.stride),
                                             (image.shape[1], image.shape[0]))
                writer.write(image)
            if args.show:
                cv2.imshow(f"yolo26n L{args.long_side}", image)
                key = cv2.waitKey(1) & 0xFF
                while True:
                    if key == ord("q"):
                        quit_all = True
                    elif key == ord(" "):
                        paused = not paused
                    if quit_all or key == ord("n") or not paused or key == ord("."):
                        break
                    key = cv2.waitKey(50) & 0xFF
                if quit_all or key == ord("n"):
                    break
            if (position + 1) % 100 == 0:
                print(f"{video_id}: {position + 1}/{len(indices)}", flush=True)
        if writer is not None:
            writer.release()
        recall = totals["tp"] / max(1, totals["tp"] + totals["fn"])
        precision = totals["tp"] / max(1, totals["tp"] + totals["fp"])
        print(f"{video_id} L{args.long_side}: conf>={args.conf:g} IoU0.5 "
              f"TP={totals['tp']} FP={totals['fp']} FN={totals['fn']} "
              f"precision={precision:.3f} recall={recall:.3f}", flush=True)
        if quit_all:
            break
    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
