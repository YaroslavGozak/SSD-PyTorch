"""Render what each ROI merger decided, frame by frame, from cached open-loop runs.

No inference is run: everything is read from an evaluation/calibration run directory
(``*_frames.jsonl``: detections, segments, packing layout, fallback reasons, latency)
and from the ROI cache (candidate ROIs of the frame), then drawn over the original
MOT17 frame. Several methods are tiled in one video so decisions can be compared
on exactly the same frames.

Per panel
  dimmed area     pixels the detector never saw (outside the used segments); no dimming on
                  a full-frame pass
  cyan            candidate ROIs (previous-frame detections; padded or, for PADP-*, unpadded)
  white (thick)   segments/chips actually given to the network (``segments_used``)
  orange          merged segments before alignment to the network stride (if different)
  green / yellow  scored GT found / missed (at the display confidence)
  blue / red      detections true positive / false positive; grey = ignored
  inset (PAD*)    the packed canvas the network saw (tiles pasted at their slots)
Banner: method, frame, mode (KEY = forced periodic full frame, FALLBACK:<reason>, ROI:<n>
segments), latency, network pixels vs a full frame, TP/FP/FN.

Examples
    python -m experiments.roi_ablation_ext.render_merger_video --long-side 1920 --padding 24 \
        --sequences MOT17-04 --methods FULL FCG FULL-TECH PAD-960 PADP-960 --max-frames 150
    python -m experiments.roi_ablation_ext.render_merger_video --long-side 1920 --padding 24 \
        --sequences MOT17-13 --methods FCG PADP-960 --cols 2 --snapshots 6
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.roi_ablation_ext.evaluation import classify_detections  # noqa: E402

OUT_ROOT = ROOT / "outputs" / "roi_ablation_ext" / "mot17"
DEFAULT_DATA_ROOT = Path(os.environ.get("MOT17_ROOT", r"E:\Datasets\MOT17\train"))

GREEN, YELLOW = (60, 220, 60), (0, 230, 255)
BLUE, RED, GREY = (255, 150, 0), (40, 40, 255), (150, 150, 150)
CYAN, WHITE, ORANGE = (255, 255, 0), (255, 255, 255), (0, 140, 255)
DIM = 0.35


def method_file(method: str) -> str:
    return method.lower().replace("-", "_") + "_frames.jsonl"


def _rect(image, box, scale, color, thickness):
    p1 = (int(round(box[0] * scale)), int(round(box[1] * scale)))
    p2 = (int(round(box[2] * scale)), int(round(box[3] * scale)))
    cv2.rectangle(image, p1, p2, color, thickness)
    return p1


def _read_frames(run_dir: Path, method: str, sequences: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    path = run_dir / method_file(method)
    if not path.exists():
        raise SystemExit(f"Missing {path} (method {method} not in this run?)")
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["video_id"] in sequences:
                rows[row["frame_id"]] = row
    return rows


def _read_rois(cache_dir: Path, sequences: Sequence[str]) -> Dict[str, List[List[float]]]:
    out: Dict[str, List[List[float]]] = {}
    with (cache_dir / "tracker_rois.jsonl").open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["video_id"] in sequences:
                out[row["frame_id"]] = row["candidate_rois_xyxy"]
    return out


def packed_canvas(frame_bgr: np.ndarray, packing: Dict[str, Any]) -> np.ndarray | None:
    """Rebuild the packed canvas (scale 1.0 tile paste) from the logged layout."""
    if not packing or not packing.get("success") or not packing.get("tiles"):
        return None
    canvas_h, canvas_w = packing["canvas_hw"]
    canvas = np.full((canvas_h, canvas_w, 3), 114, dtype=np.uint8)
    for tile in packing["tiles"]:
        sx1, sy1, sx2, sy2 = tile["source_box"]
        dx1, dy1, dx2, dy2 = tile["destination_box"]
        crop = frame_bgr[max(0, sy1):sy2, max(0, sx1):sx2]
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, (dx2 - dx1, dy2 - dy1), interpolation=cv2.INTER_AREA)
        canvas[dy1:dy2, dx1:dx2] = crop
    return canvas


def draw_panel(frame_bgr, record, rois, gt, panel_width, display_conf, label):
    height, width = frame_bgr.shape[:2]
    scale = panel_width / float(width)
    panel = cv2.resize(frame_bgr, (panel_width, int(round(height * scale))), interpolation=cv2.INTER_AREA)
    segments = record["segments_used_xyxy"]
    full_frame_pass = len(segments) == 1 and list(segments[0]) == [0, 0, width, height]
    if not full_frame_pass:
        keep = np.zeros(panel.shape[:2], dtype=bool)
        for x1, y1, x2, y2 in segments:
            keep[int(y1 * scale):int(np.ceil(y2 * scale)), int(x1 * scale):int(np.ceil(x2 * scale))] = True
        panel[~keep] = (panel[~keep] * DIM).astype(np.uint8)

    gt_boxes = np.array([g[:4] for g in gt], dtype=np.float64).reshape(-1, 4)
    gt_code = np.array([int(g[4]) for g in gt], dtype=np.int64)
    dets = [d for d in record["detections"] if d["confidence"] >= display_conf]
    det_boxes = np.array([d["bbox"] for d in dets], dtype=np.float64).reshape(-1, 4)
    det_scores = np.array([d["confidence"] for d in dets], dtype=np.float64)
    status, gt_found = classify_detections(det_boxes, det_scores, gt_boxes, gt_code)
    tp, fp = status.count("tp"), status.count("fp")
    fn = int(((gt_code == 0) & ~gt_found).sum())

    for box in rois:
        _rect(panel, box, scale, CYAN, 1)
    for box, code, found in zip(gt_boxes, gt_code, gt_found):
        if code == 0:
            _rect(panel, box, scale, GREEN if found else YELLOW, 1 if found else 2)
    for box, state in zip(det_boxes, status):
        _rect(panel, box, scale, {"tp": BLUE, "fp": RED, "ignored": GREY}[state], 1)
    if not full_frame_pass:
        for box in record["method_segments_xyxy"]:
            _rect(panel, box, scale, ORANGE, 1)
        for box in segments:
            _rect(panel, box, scale, WHITE, 2)

    if record["forced_full_frame"]:
        mode = "FIRST(full)" if record["common_forced_fallback_reason"] == "no_segments" else "KEY(full)"
    elif record["fallback_reason"]:
        mode = f"FALLBACK:{record['fallback_reason'].split(':')[-1]}"
    elif full_frame_pass:
        mode = "FULL-FRAME"
    else:
        mode = f"ROI:{record['method_segment_count']}seg"
    text = (f"{label} f{record['frame_index']:04d} {mode} {1000 * record['total_latency_s']:.0f}ms "
            f"px={record['tensor_pixels_over_full_frame_input']:.2f} rois={record['candidate_roi_count']} "
            f"TP{tp} FP{fp} FN{fn}")
    cv2.rectangle(panel, (0, 0), (panel.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(panel, text, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.46, WHITE, 1, cv2.LINE_AA)

    canvas = packed_canvas(frame_bgr, record.get("packing") or {})
    if canvas is not None:
        inset_w = max(80, int(0.34 * panel.shape[1]))
        inset_h = int(round(canvas.shape[0] * inset_w / canvas.shape[1]))
        inset = cv2.resize(canvas, (inset_w, inset_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(inset, (0, 0), (inset_w - 1, inset_h - 1), WHITE, 2)
        y0, x0 = panel.shape[0] - inset_h - 4, panel.shape[1] - inset_w - 4
        panel[y0:y0 + inset_h, x0:x0 + inset_w] = inset
    return panel


def tile(panels: List[np.ndarray], cols: int) -> np.ndarray:
    rows = []
    for start in range(0, len(panels), cols):
        row = panels[start:start + cols]
        while len(row) < cols:
            row.append(np.zeros_like(panels[0]))
        rows.append(np.hstack(row))
    return np.vstack(rows)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--long-side", type=int, required=True)
    parser.add_argument("--padding", type=int, required=True)
    parser.add_argument("--scope", default="evaluation", choices=["evaluation", "calibration"])
    parser.add_argument("--conf", type=float, default=0.10, help="operational confidence of the ROI cache")
    parser.add_argument("--stride", type=int, default=2, help="frame stride of the run (for the run name)")
    parser.add_argument("--run-name", default=None, help="default eval_c{conf}_p{padding}_stride{stride}")
    parser.add_argument("--sequences", nargs="+", required=True)
    parser.add_argument("--methods", nargs="+", default=["FULL", "FCG", "FULL-TECH", "PAD-960", "PADP-960"])
    parser.add_argument("--display-conf", type=float, default=0.25, help="detections drawn/scored at >= this")
    parser.add_argument("--cols", type=int, default=2)
    parser.add_argument("--panel-width", type=int, default=800)
    parser.add_argument("--start", type=int, default=0, help="first evaluated frame position")
    parser.add_argument("--max-frames", type=int, default=0, help="0 = all")
    parser.add_argument("--fps", type=float, default=5.0, help="playback fps (evaluated frames are sparse)")
    parser.add_argument("--snapshots", type=int, default=0, help="also write N evenly spaced PNG grids")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--manifest", type=Path, default=OUT_ROOT / "manifest" / "frames.jsonl")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_ROOT / "merger_videos")
    args = parser.parse_args(argv)

    run_name = args.run_name or f"eval_c{args.conf:.2f}_p{args.padding}_stride{args.stride}"
    base = OUT_ROOT / f"L{args.long_side}" / ("evaluation" if args.scope == "evaluation" else "calibration")
    run_dir = base / "runs" / run_name
    cache_dir = base / "cache"
    if not run_dir.is_dir():
        raise SystemExit(f"Run directory not found: {run_dir}")

    frames = {m: _read_frames(run_dir, m, args.sequences) for m in args.methods}
    rois_padded = _read_rois(cache_dir / f"rois_c{args.conf:.2f}_p{args.padding}", args.sequences)
    p0_dir = cache_dir / f"rois_c{args.conf:.2f}_p0"
    rois_paper = _read_rois(p0_dir, args.sequences) if any(m.startswith("PADP-") for m in args.methods) else {}

    manifest: Dict[str, Dict[str, Any]] = {}
    with args.manifest.open("r", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record["video_id"] in args.sequences:
                manifest[f"{record['video_id']}:{record['frame_index']}"] = record

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"L{args.long_side}_p{args.padding}_{'-'.join(m.lower() for m in args.methods)}"
    for video_id in args.sequences:
        ids = sorted(
            (fid for fid, row in frames[args.methods[0]].items() if row["video_id"] == video_id),
            key=lambda fid: frames[args.methods[0]][fid]["frame_order_index"],
        )[args.start:]
        if args.max_frames:
            ids = ids[: args.max_frames]
        if not ids:
            print(f"{video_id}: no frames in run", flush=True)
            continue
        step = max(1, len(ids) // args.snapshots) if args.snapshots else 0
        snapshot_positions = {i * step for i in range(args.snapshots)} if args.snapshots else set()
        writer = None
        for position, frame_id in enumerate(ids):
            if args.no_video and position not in snapshot_positions:
                continue
            meta = manifest[frame_id]
            frame = cv2.imread(str(args.data_root / meta["image"]), cv2.IMREAD_COLOR)
            if frame is None:
                raise OSError(f"Cannot read {args.data_root / meta['image']}")
            panels = []
            for method in args.methods:
                record = frames[method][frame_id]
                rois = (rois_paper if record["roi_input"] == "paper_padding0" else rois_padded).get(frame_id, [])
                panels.append(draw_panel(frame, record, rois, meta["gt"], args.panel_width,
                                         args.display_conf, method))
            image = tile(panels, args.cols)
            if not args.no_video:
                if writer is None:
                    out = args.output_dir / f"{video_id}_{stem}.mp4"
                    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                                             (image.shape[1], image.shape[0]))
                writer.write(image)
            if position in snapshot_positions:
                cv2.imwrite(str(args.output_dir / f"{video_id}_{stem}_f{meta['frame_index']:04d}.png"), image)
            if (position + 1) % 50 == 0:
                print(f"{video_id}: {position + 1}/{len(ids)}", flush=True)
        if writer is not None:
            writer.release()
        print(f"{video_id}: {len(ids)} frames -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
