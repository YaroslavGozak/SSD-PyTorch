"""Render MOT17 sequences with scored GT and ignore regions (data sanity check).

Reads ``frames.jsonl`` only (no model). Scored GT is green, low-visibility
pedestrians are magenta, distractor-class ignore regions (2/7/8/12) are orange.

    python -m experiments.roi_ablation_ext.render_gt_video --sequences MOT17-09 \
        --snapshots 4 --no-video
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2

from dataset.mot17 import IGNORE_CODES

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "outputs" / "roi_ablation_ext" / "mot17" / "manifest" / "frames.jsonl"
DEFAULT_DATA_ROOT = Path(os.environ.get("MOT17_ROOT", r"E:\Datasets\MOT17\train"))
DEFAULT_OUTPUT = ROOT / "outputs" / "roi_ablation_ext" / "mot17" / "gt_videos"
COLORS = {  # BGR
    IGNORE_CODES[""]: (60, 220, 60),
    IGNORE_CODES["low_visibility"]: (220, 60, 220),
    IGNORE_CODES["distractor_class"]: (0, 140, 255),
    IGNORE_CODES["not_considered"]: (160, 160, 160),
}


def draw_frame(image, record, scale):
    counts = {code: 0 for code in COLORS}
    for x1, y1, x2, y2, code, track_id, visibility in record["gt"]:
        code = int(code)
        counts[code] += 1
        p1 = (int(round(x1 * scale)), int(round(y1 * scale)))
        p2 = (int(round(x2 * scale)), int(round(y2 * scale)))
        cv2.rectangle(image, p1, p2, COLORS[code], 1 if code else 2)
        if code == 0:
            cv2.putText(image, str(int(track_id)), (p1[0], max(10, p1[1] - 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLORS[0], 1, cv2.LINE_AA)
    banner = (
        f"{record['video_id']} f{record['frame_index']:04d} {record['split']}/{record['camera']} "
        f"scored={counts[0]} low_vis={counts[2]} distractor={counts[1]}"
    )
    cv2.rectangle(image, (0, 0), (image.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(image, banner, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    return image


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sequences", nargs="+", help="video ids; default all")
    parser.add_argument("--width", type=int, default=960, help="output width in pixels")
    parser.add_argument("--stride", type=int, default=1, help="render every Nth frame")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--snapshots", type=int, default=0,
                        help="also write N evenly spaced PNGs per sequence")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args(argv)

    by_video = {}
    with args.manifest.open("r", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if args.sequences and record["video_id"] not in args.sequences:
                continue
            by_video.setdefault(record["video_id"], []).append(record)
    if not by_video:
        raise SystemExit("No frames selected")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for video_id, records in by_video.items():
        selected = records[:: max(1, args.stride)]
        if args.max_frames:
            selected = selected[: args.max_frames]
        snapshot_indices = set()
        if args.snapshots > 0:
            step = max(1, len(selected) // args.snapshots)
            snapshot_indices = {i * step for i in range(args.snapshots) if i * step < len(selected)}
        writer = None
        for position, record in enumerate(selected):
            if args.no_video and position not in snapshot_indices:
                continue
            image = cv2.imread(str(args.data_root / record["image"]), cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(f"Cannot read {args.data_root / record['image']}")
            scale = args.width / float(image.shape[1])
            image = cv2.resize(image, (args.width, int(round(image.shape[0] * scale))),
                               interpolation=cv2.INTER_AREA)
            image = draw_frame(image, record, scale)
            if not args.no_video:
                if writer is None:
                    writer = cv2.VideoWriter(
                        str(args.output_dir / f"{video_id}_gt.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        float(record["fps"]) / max(1, args.stride),
                        (image.shape[1], image.shape[0]),
                    )
                writer.write(image)
            if position in snapshot_indices:
                cv2.imwrite(str(args.output_dir / f"{video_id}_f{record['frame_index']:04d}.png"), image)
        if writer is not None:
            writer.release()
        print(f"{video_id}: rendered {len(selected)} frames -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
