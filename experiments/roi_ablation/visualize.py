"""Create non-overwriting synthetic and real-frame ROI method illustrations."""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from experiments.roi_ablation.roi_methods import (
    build_priority_map,
    generate_focus_chips,
    pack_rois,
)
from tools.trackers.static_padding_tracker import StaticPaddingTracker


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METRICS = (
    ROOT / "final_experiments" / "pilot_windows" / "pipeline_smoke_frame_metrics.csv"
)
DEFAULT_OUTPUT = ROOT / "outputs" / "roi_ablation" / "01_implementation_visuals"
BASE_INPUT_HW = (320, 320)
PAD_CANVAS_HW = (288, 288)
FOCUS_CELL_SIZE = 16


def _read_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _scale_rois(rois, source_hw, target_hw):
    source_h, source_w = source_hw
    target_h, target_w = target_hw
    output = []
    for x1, y1, x2, y2 in rois:
        scaled = (
            int(math.floor(x1 * target_w / source_w)),
            int(math.floor(y1 * target_h / source_h)),
            int(math.ceil(x2 * target_w / source_w)),
            int(math.ceil(y2 * target_h / source_h)),
        )
        scaled = (
            max(0, min(target_w, scaled[0])),
            max(0, min(target_h, scaled[1])),
            max(0, min(target_w, scaled[2])),
            max(0, min(target_h, scaled[3])),
        )
        if scaled[2] > scaled[0] and scaled[3] > scaled[1]:
            output.append(scaled)
    return output


def _find_real_example(rows):
    candidates = [
        row for row in rows
        if row.get("model") == "yolo26n" and row.get("mode") == "FF"
    ]
    candidates.sort(key=lambda row: (
        row.get("run", ""),
        row.get("video_id", ""),
        int(row.get("frame_index", -1)),
    ))
    by_video = {}
    for row in candidates:
        by_video.setdefault((row.get("run"), row.get("video_id")), []).append(row)

    for sequence in by_video.values():
        sequence.sort(key=lambda row: int(row.get("frame_index", -1)))
        for previous, current in zip(sequence, sequence[1:]):
            if int(current["frame_index"]) != int(previous["frame_index"]) + 1:
                continue
            image_path = Path(current["image"])
            frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            detections = json.loads(previous["operational_prediction_records"])
            if not detections:
                continue
            tracker = StaticPaddingTracker(
                pad_x=int(float(previous["padding"])),
                pad_y=int(float(previous["padding"])),
                conf_det_min=float(previous["operational_conf"]),
                model_input_size=BASE_INPUT_HW,
                hold_last_for_frames=0,
            )
            tracker_result = tracker.update(
                detections, frame_shape=frame.shape[:2]
            )
            source_rois = [item["roi"] for item in tracker_result["rois"]]
            model_rois = _scale_rois(source_rois, frame.shape[:2], BASE_INPUT_HW)
            packed = pack_rois(
                cv2.resize(frame, (BASE_INPUT_HW[1], BASE_INPUT_HW[0])),
                model_rois,
                canvas_hw=PAD_CANVAS_HW,
            )
            if packed.success:
                return previous, current, frame, source_rois, model_rois, packed
    raise RuntimeError(
        "No adjacent YOLO26n smoke frames with detections produced a packable ROI set"
    )


def _draw_boxes(image, boxes, color, label):
    canvas = image.copy()
    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(canvas, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), color, 2)
        cv2.putText(
            canvas, f"{label}{index}", (x1, max(14, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
        )
    return canvas


def _write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write visualization: {path}")


def create_visualizations(metrics_path, output_dir):
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Pilot frame metrics do not exist: {metrics_path}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty directory: {output_dir}")

    previous, current, frame, source_rois, model_rois, packed = _find_real_example(
        _read_rows(metrics_path)
    )
    frame_h, frame_w = frame.shape[:2]
    focus_map = build_priority_map(
        model_rois, BASE_INPUT_HW, cell_size=FOCUS_CELL_SIZE
    )
    focus = generate_focus_chips(
        focus_map,
        BASE_INPUT_HW,
        cell_size=FOCUS_CELL_SIZE,
        threshold=0.5,
        dilation_size=3,
        min_chip_cells=16,
    )
    focus_source_rois = _scale_rois(
        focus.chips, BASE_INPUT_HW, (frame_h, frame_w)
    )
    y_grid, x_grid = np.indices((256, 320))
    synthetic = np.stack(
        (x_grid * 3 % 256, y_grid * 3 % 256, (x_grid + y_grid) % 256),
        axis=2,
    ).astype(np.uint8)
    synthetic_rois = [(12, 16, 92, 88), (70, 50, 150, 124), (205, 18, 286, 96)]
    synthetic_pack = pack_rois(synthetic, synthetic_rois, (224, 224))
    if not synthetic_pack.success:
        raise RuntimeError(f"Synthetic PaD visualization failed: {synthetic_pack.reason}")
    output_dir.mkdir(parents=True, exist_ok=True)

    roi_overlay = _draw_boxes(frame, source_rois, (255, 180, 0), "ROI")
    focus_overlay = _draw_boxes(frame, focus_source_rois, (0, 0, 255), "CHIP")
    tile_overlay = packed.canvas.copy()
    for index, tile in enumerate(packed.tiles):
        x1, y1, x2, y2 = tile.destination_box
        cv2.rectangle(tile_overlay, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 0), 1)
        cv2.putText(
            tile_overlay, f"tile{index}", (x1, max(12, y1 + 12)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1, cv2.LINE_AA,
        )
    enlarged_map = cv2.resize(
        focus.priority_map * 255,
        (BASE_INPUT_HW[1], BASE_INPUT_HW[0]),
        interpolation=cv2.INTER_NEAREST,
    )

    _write_image(output_dir / "real_frame_previous_detection_rois.jpg", roi_overlay)
    _write_image(output_dir / "real_frame_focus_chips.jpg", focus_overlay)
    _write_image(output_dir / "real_frame_priority_map.png", enlarged_map)
    _write_image(output_dir / "real_frame_packed_canvas.jpg", tile_overlay)

    synthetic_overlay = _draw_boxes(synthetic, synthetic_rois, (255, 180, 0), "ROI")
    _write_image(output_dir / "synthetic_roi_geometry.jpg", synthetic_overlay)
    _write_image(output_dir / "synthetic_packed_canvas.jpg", synthetic_pack.canvas)

    metadata = {
        "illustration_only": True,
        "real_frame": str(Path(current["image"])),
        "previous_frame_index": int(previous["frame_index"]),
        "current_frame_index": int(current["frame_index"]),
        "video_id": current["video_id"],
        "model": current["model"],
        "source_detection": "saved operational detections from previous-frame FF smoke",
        "evaluation_split_warning": (
            "Smoke visualization only; not an independent evaluation or benchmark."
        ),
        "base_model_input_hw": list(BASE_INPUT_HW),
        "pad_canvas_hw": list(PAD_CANVAS_HW),
        "roi_proposal": {
            "tracker": "StaticPaddingTracker",
            "operational_confidence": float(previous["operational_conf"]),
            "padding_model_pixels_xy": [
                int(float(previous["padding"])),
                int(float(previous["padding"])),
            ],
            "tracker_hold_last_for_frames": 0,
        },
        "source_rois_xyxy": source_rois,
        "model_input_rois_xyxy": model_rois,
        "pack": packed.metadata(),
        "focus_chip_config": {
            "cell_size": FOCUS_CELL_SIZE,
            "threshold": 0.5,
            "dilation_size": 3,
            "min_chip_cells": 16,
            "priority_map_origin": "rasterized shared previous-frame ROI proposals",
        },
        "focus_chips_xyxy_model_input": [list(box) for box in focus.chips],
        "synthetic_pack": synthetic_pack.metadata(),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    metadata = create_visualizations(args.frame_metrics, args.output_dir)
    print(f"Visualizations saved to {args.output_dir}")
    print(
        f"Real frame {metadata['video_id']}:{metadata['current_frame_index']}; "
        f"{metadata['pack']['tile_count']} PaD tiles, "
        f"{len(metadata['focus_chips_xyxy_model_input'])} FocusChips"
    )


if __name__ == "__main__":
    main()
