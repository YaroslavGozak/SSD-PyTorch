"""Render VisDrone-VID sequences (at the processing size) with ground truth.

Reads ``frames.jsonl`` and the downscaled frames only (no model). Scored GT is coloured by
project class; ignore regions are drawn in grey (official ignored region), orange
(tricycle / awning-tricycle / others) and magenta (heavily occluded object).

    python -m experiments.roi_ablation_ext.render_visdrone_gt_video --sequences uav0000339_00001_v
    python -m experiments.roi_ablation_ext.render_visdrone_gt_video --split calibration --snapshots 4 --no-video
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2

from dataset.visdrone_vid import IGNORE_CODES, PROJECT_CLASSES

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "outputs" / "roi_ablation_ext" / "visdrone" / "manifest" / "frames.jsonl"
DEFAULT_DATA_ROOT = Path(os.environ.get("VISDRONE_DOWNSAMPLED_ROOT", r"E:\Datasets\VisDrone2019-VID-val-1344x756"))
DEFAULT_OUTPUT = ROOT / "outputs" / "roi_ablation_ext" / "visdrone" / "gt_videos"
CLASS_COLORS = {  # BGR, by project label
    1: (60, 220, 60), 2: (255, 200, 0), 3: (40, 40, 255), 4: (0, 230, 255), 5: (255, 0, 200), 6: (255, 128, 0),
}
IGNORE_COLORS = {
    IGNORE_CODES["distractor_class"]: (0, 140, 255),
    IGNORE_CODES["low_visibility"]: (220, 60, 220),
    IGNORE_CODES["not_considered"]: (160, 160, 160),
}


def draw_frame(image, record, scale, show_ids):
    per_class = {label: 0 for label in CLASS_COLORS}
    ignored = {code: 0 for code in IGNORE_COLORS}
    for x1, y1, x2, y2, code, track_id, _visibility, label in record["gt"]:
        code, label = int(code), int(label)
        p1 = (int(round(x1 * scale)), int(round(y1 * scale)))
        p2 = (int(round(x2 * scale)), int(round(y2 * scale)))
        if code == 0:
            per_class[label] += 1
            cv2.rectangle(image, p1, p2, CLASS_COLORS[label], 1)
            if show_ids:
                cv2.putText(image, str(int(track_id)), (p1[0], max(10, p1[1] - 2)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, CLASS_COLORS[label], 1, cv2.LINE_AA)
        else:
            ignored[code] += 1
            cv2.rectangle(image, p1, p2, IGNORE_COLORS[code], 2)
    cv2.rectangle(image, (0, 0), (image.shape[1], 22), (0, 0, 0), -1)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def put(text, x, color):
        cv2.putText(image, text, (x, 15), font, 0.46, color, 1, cv2.LINE_AA)
        return x + cv2.getTextSize(text, font, 0.46, 1)[0][0] + 14

    x = 6
    head = f"{record['video_id'][3:11]} f{record['frame_index']:04d} {record['split']}/{record['camera']}"
    x = put(head, x, (255, 255, 255)) + 10
    for label, count in per_class.items():
        x = put(f"{PROJECT_CLASSES[label]}={count}", x, CLASS_COLORS[label])
    for code, name in ((1, "tricycle/other"), (2, "occluded"), (3, "region")):
        x = put(f"{name}={ignored[code]}", x, IGNORE_COLORS[code])
    return image


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sequences", nargs="+", help="video ids; default all in the manifest")
    parser.add_argument("--split", choices=["calibration", "evaluation"])
    parser.add_argument("--width", type=int, default=1344, help="output width in pixels")
    parser.add_argument("--stride", type=int, default=1, help="render every Nth frame")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--ids", action="store_true", help="draw track ids")
    parser.add_argument("--snapshots", type=int, default=0, help="also write N evenly spaced PNGs per sequence")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args(argv)

    by_video = {}
    with args.manifest.open("r", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if args.sequences and record["video_id"] not in args.sequences:
                continue
            if args.split and record["split"] != args.split:
                continue
            by_video.setdefault(record["video_id"], []).append(record)
    if not by_video:
        raise SystemExit("No frames selected")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for video_id, records in by_video.items():
        selected = records[:: max(1, args.stride)]
        if args.max_frames:
            selected = selected[: args.max_frames]
        step = max(1, len(selected) // args.snapshots) if args.snapshots else 0
        snapshot_indices = {i * step for i in range(args.snapshots) if i * step < len(selected)} if step else set()
        writer = None
        for position, record in enumerate(selected):
            if args.no_video and position not in snapshot_indices:
                continue
            image = cv2.imread(str(args.data_root / record["image"]), cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(f"Cannot read {args.data_root / record['image']}")
            scale = args.width / float(image.shape[1])
            image = cv2.resize(image, (args.width, int(round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
            image = draw_frame(image, record, scale, args.ids)
            if not args.no_video:
                if writer is None:
                    writer = cv2.VideoWriter(str(args.output_dir / f"{video_id}_gt.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"),
                                             float(record["fps"]) / max(1, args.stride),
                                             (image.shape[1], image.shape[0]))
                writer.write(image)
            if position in snapshot_indices:
                cv2.imwrite(str(args.output_dir / f"{video_id}_f{record['frame_index']:04d}.png"), image)
        if writer is not None:
            writer.release()
        print(f"{video_id}: rendered {len(selected)} frames -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
